"""
The cost agent.

Estimates what the planned SQL will cost BEFORE anything runs, without scanning data:
  1. parse each query (sqlglot) to find the tables and columns it uses
  2. read each table's size in S3 (a cheap S3 listing, no data is read)
  3. Parquet is columnar, so Athena only reads the columns a query uses:
       low  estimate = table size x (columns used / all columns)
       high estimate = full table size (no partition pruning, all columns)
  4. Athena bills $5 per TB scanned, with a 10 MB minimum per query

The numbers are computed in code, not by the LLM. The LLM cost agent only
comments on them (is it worth it, how to make it cheaper).
"""
import os

import awswrangler as wr
import sqlglot
from sqlglot import exp

from orchestrator.athena_tools import DB, MIN_BILLED, PRICE_PER_TB

BUDGET_USD = float(os.environ.get("BUDGET_USD", "1.00"))  # cap for the execution phase

# Rough token use of the execution phase (step 5): each query is run and read by an
# agent, then the Orchestrator writes the report. Rough guesses: adjust after real runs.
EXEC_TOKENS_PER_QUERY = (4000, 500)   # (input, output)
EXEC_TOKENS_REPORT = (6000, 1000)

_tables = {}


def table_info(table: str) -> dict:
    """Columns and S3 size of one table (cached)."""
    if table not in _tables:
        cols = wr.catalog.table(database=DB, table=table)
        location = wr.catalog.get_table_location(database=DB, table=table)
        sizes = wr.s3.size_objects(path=location.rstrip("/") + "/")
        _tables[table] = {
            "columns": [c.lower() for c in cols["Column Name"]],
            "bytes": sum(s or 0 for s in sizes.values()),
        }
    return _tables[table]


def athena_usd(nbytes: float) -> float:
    return max(nbytes, MIN_BILLED) / 1024**4 * PRICE_PER_TB


def estimate_query(sql: str) -> dict:
    est = {"sql": sql, "tables": [], "bytes_low": 0.0, "bytes_high": 0.0, "error": None}
    try:
        tree = sqlglot.parse_one(sql, read="trino")
    except Exception as e:
        est["error"] = f"could not parse SQL: {e}"
        return est

    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    tables = {t.name.lower() for t in tree.find_all(exp.Table)} - ctes
    columns = {c.name.lower() for c in tree.find_all(exp.Column)}
    select_star = any(
        isinstance(p, exp.Star) or (isinstance(p, exp.Column) and isinstance(p.this, exp.Star))
        for s in tree.find_all(exp.Select) for p in s.expressions
    )

    if not tables:
        est["error"] = "no table found in this query"

    for t in sorted(tables):
        try:
            info = table_info(t)
        except Exception as e:
            est["error"] = f"unknown table {t}: {e}"
            continue
        n = len(info["columns"]) or 1
        used = n if select_star else max(1, len(columns & set(info["columns"])))
        est["tables"].append({"table": t, "bytes": info["bytes"], "columns_used": used, "columns_total": n})
        est["bytes_low"] += info["bytes"] * used / n
        est["bytes_high"] += info["bytes"]

    est["usd_low"] = athena_usd(est["bytes_low"])
    est["usd_high"] = athena_usd(est["bytes_high"])
    return est


def build_quote(sql_plan: list[str], tracker) -> dict:
    queries = [estimate_query(q) for q in sql_plan]
    athena_low = sum(q["usd_low"] for q in queries if "usd_low" in q)
    athena_high = sum(q["usd_high"] for q in queries if "usd_high" in q)

    n = len(sql_plan)
    tin = EXEC_TOKENS_PER_QUERY[0] * n + EXEC_TOKENS_REPORT[0]
    tout = EXEC_TOKENS_PER_QUERY[1] * n + EXEC_TOKENS_REPORT[1]
    llm_exec = tracker.usd(tin, tout) or 0.0

    exec_low = athena_low + llm_exec
    exec_high = athena_high + llm_exec * 1.5   # agents often need a retry or two
    return {
        "queries": queries,
        "athena_usd": (athena_low, athena_high),
        "llm_exec_usd": llm_exec,
        "execution_usd": (exec_low, exec_high),
        "budget_usd": BUDGET_USD,
        "within_budget": exec_high <= BUDGET_USD,
        "errors": [q["error"] for q in queries if q["error"]],
    }


def mb(nbytes: float) -> str:
    return f"{nbytes / 1024**2:,.1f} MB"


def format_quote(quote: dict, meeting_usd: float) -> str:
    lines = ["Estimate per query (Athena, before running):"]
    for i, q in enumerate(quote["queries"], 1):
        if q["error"] and not q["tables"]:
            lines.append(f"  {i}. could not estimate ({q['error']})")
            continue
        lines.append(f"  {i}. scans {mb(q['bytes_low'])} to {mb(q['bytes_high'])}"
                     f"  ->  ${q['usd_low']:.5f} to ${q['usd_high']:.5f}")
    a_lo, a_hi = quote["athena_usd"]
    e_lo, e_hi = quote["execution_usd"]
    lines += [
        "",
        f"Meeting so far (spent):   ${meeting_usd:.4f}",
        f"Execution, Athena:        ${a_lo:.5f} to ${a_hi:.5f}",
        f"Execution, LLM agents:    ~${quote['llm_exec_usd']:.4f} (rough)",
        f"Execution total:          ${e_lo:.4f} to ${e_hi:.4f}",
        f"Budget cap:               ${quote['budget_usd']:.2f}  "
        + ("✓ within budget" if quote["within_budget"] else "✗ OVER BUDGET"),
    ]
    if quote["errors"]:
        lines.append("Warnings: " + "; ".join(quote["errors"]))
    return "\n".join(lines)


COST_AGENT_PROMPT = (
    "You are the Cost agent in a planning meeting. You get the agreed SQL plan and a cost "
    "estimate computed by code. Do not invent or change any number. In at most 60 words: "
    "say whether the cost is reasonable for the value, point to the most expensive query, "
    "and suggest one concrete way to make it cheaper if there is one (fewer columns, a filter, "
    "a partition, merging queries). If it is already cheap, say so briefly."
)


def cost_agent_turn(model, verdict, tracker) -> tuple[str, dict]:
    """Returns (message for the thread, quote dict)."""
    quote = build_quote(verdict.sql_plan, tracker)
    numbers = format_quote(quote, meeting_usd=tracker.rows()[-1][3] or 0.0)
    plan = "\n".join(f"{i}. {q}" for i, q in enumerate(verdict.sql_plan, 1))

    reply = model.invoke([
        ("system", COST_AGENT_PROMPT),
        ("human", f"SQL plan:\n{plan}\n\nCost estimate:\n{numbers}"),
    ])
    tracker.add("Cost agent", reply)

    # recompute so the meeting cost includes the cost agent's own tokens
    numbers = format_quote(quote, meeting_usd=tracker.rows()[-1][3] or 0.0)
    quote["meeting_usd"] = tracker.rows()[-1][3]
    return f"{numbers}\n\n{reply.text}", quote
