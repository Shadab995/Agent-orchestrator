"""
Tools the agents use to talk to Athena.
Read-only on purpose: an agent can look at tables and run SELECT queries, nothing else.
"""
import os
import re
import threading

import awswrangler as wr
from langchain.tools import tool

BUCKET = os.environ.get("S3_BUCKET", "s3://agent-orchestrator-yourname")
DB = os.environ.get("ATHENA_DB", "agent_demo")
WORKGROUP = os.environ.get("ATHENA_WORKGROUP", "primary")
PRICE_PER_TB = 5.0          # Athena: $5 per TB scanned
MIN_BILLED = 10 * 1024**2   # Athena bills at least 10 MB per query
MAX_ROWS = 50               # never send more than this many rows back to the model

# Running total of what the agents spent on Athena in this session.
# Agents can run in parallel, so updates go through a lock.
athena_spend = {"queries": 0, "bytes": 0, "usd": 0.0}
_spend_lock = threading.Lock()

ALLOWED = re.compile(r"^\s*(select|with|show|describe)\b", re.IGNORECASE)

# Set by run.py during execution:
#   GUARD(sql)  -> refusal message, or None to allow (it may reserve budget for the query)
#   RELEASE()   -> called when an allowed query has finished, to free that reservation
GUARD = None
RELEASE = None


def _table_names() -> list[str]:
    try:
        tables = wr.catalog.tables(database=DB)
    except Exception:
        return []
    return [] if tables.empty else tables["Table"].tolist()


@tool
def list_tables() -> str:
    """List the tables in the analytics database. Only these tables exist."""
    try:
        names = wr.catalog.tables(database=DB)["Table"].tolist()
    except Exception as e:
        return f"Could not list tables in database {DB}: {e}"
    return ", ".join(names) if names else f"No tables in database {DB}."


@tool
def describe_table(table: str) -> str:
    """Show the columns and types of one table. Use this before writing SQL.
    Only tables returned by list_tables exist."""
    name = table.strip().strip('"`').split(".")[-1]   # accept "agent_demo.events" too
    try:
        cols = wr.catalog.table(database=DB, table=name)
    except Exception:
        available = ", ".join(_table_names()) or "none"
        return (f"Table '{table}' does not exist in database {DB}. "
                f"Available tables: {available}. Use only these.")
    return cols.to_string(index=False)


@tool
def run_sql(sql: str) -> str:
    """Run ONE read-only SQL query (Athena / Trino dialect) and return the result.
    Only SELECT, WITH, SHOW or DESCRIBE are allowed. Prefer aggregated queries:
    at most 50 rows come back."""
    if not ALLOWED.match(sql) or ";" in sql.strip().rstrip(";"):
        return "Refused: only a single read-only query (SELECT/WITH/SHOW/DESCRIBE) is allowed."
    guard, release = GUARD, RELEASE   # read once: they can change while we run
    if guard is not None:
        refusal = guard(sql)
        if refusal:
            return refusal

    try:
        df = wr.athena.read_sql_query(
            sql.strip().rstrip(";"),
            database=DB,
            workgroup=WORKGROUP,
            s3_output=f"{BUCKET}/athena-results/",
            ctas_approach=False,
        )
    except Exception as e:  # give the error back to the agent so it can fix its SQL
        if guard is not None and release is not None:
            release()
        return f"Query failed: {e}"

    meta = getattr(df, "query_metadata", None) or {}
    scanned = meta.get("Statistics", {}).get("DataScannedInBytes", 0) or 0
    cost = max(scanned, MIN_BILLED) / 1024**4 * PRICE_PER_TB
    with _spend_lock:
        athena_spend["queries"] += 1
        athena_spend["bytes"] += scanned
        athena_spend["usd"] += cost
    if guard is not None and release is not None:
        release()

    note = f"\n(scanned {scanned / 1024**2:.2f} MB, cost ${cost:.6f})"
    if len(df) > MAX_ROWS:
        return df.head(MAX_ROWS).to_string(index=False) + f"\n... {len(df)} rows total, first {MAX_ROWS} shown" + note
    return df.to_string(index=False) + note
