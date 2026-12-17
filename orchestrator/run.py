"""
The full flow, like a sprint planning, inside a conversation.

  0. Front desk: is this message a new task, a question, or just "well done"?
     Only a new task starts the steps below.
  1. Planning meeting (metadata only)          -> meeting cost
  2. Verdict + Cost agent quote                -> execution estimate
  3. YOU: approve / edit / reject
  4. Execution: assigned agents run their part with run_sql, wave by wave;
     agents in the same wave work in parallel, under a hard budget cap (BUDGET_USD)
  5. Orchestrator report: the answer, who did what, actual cost vs estimate

Usage:
    python cli.py                                              # chat
    python cli.py "Why did ratings drop in Marseille this autumn?"   # first message given
Type "exit" to stop.
"""
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from langchain.agents import create_agent
from rich.table import Table

from orchestrator import athena_tools
from orchestrator.athena_tools import athena_spend, describe_table, list_tables, run_sql
from orchestrator.cost import CostTracker
from orchestrator.estimator import BUDGET_USD, estimate_query
from orchestrator.front_desk import remember, remember_run, understand
from orchestrator.meeting import (MODEL, console, decide, discuss, make_model, match_member, role_prompt,
                                  save, say, show_costs)

meeting_tracker = CostTracker(MODEL)
exec_tracker = CostTracker(MODEL)


def reset_costs() -> None:
    """Fresh cost counters for a new run."""
    global meeting_tracker, exec_tracker
    meeting_tracker = CostTracker(MODEL)
    exec_tracker = CostTracker(MODEL)
    athena_spend.update(queries=0, bytes=0, usd=0.0)


# ---------------------------------------------------------------- budget cap

def exec_spent() -> float:
    llm = exec_tracker.rows()[-1][3] or 0.0
    return llm + athena_spend["usd"]


# Agents run in parallel, so each allowed query RESERVES its worst-case cost until it
# finishes. Two agents can't both squeeze under the cap at the same moment.
_budget_lock = threading.Lock()
_reserved = {"usd": 0.0}
_mine = threading.local()   # the reservation of the query running in this thread


def budget_guard(sql: str):
    """Called by run_sql before every query. Returns a refusal message, or None to allow."""
    worst = estimate_query(sql).get("usd_high", 0.0)
    with _budget_lock:
        spent = exec_spent()
        if spent + _reserved["usd"] + worst > BUDGET_USD:
            return (f"Refused by budget cap: ${BUDGET_USD:.2f} would be exceeded "
                    f"(spent ${spent:.4f}, reserved by running queries ${_reserved['usd']:.4f}, "
                    f"this query could cost up to ${worst:.5f}). Stop and report what you have.")
        _reserved["usd"] += worst
        _mine.usd = worst
    return None


def release_budget():
    """Called by run_sql when an allowed query has finished."""
    with _budget_lock:
        _reserved["usd"] = max(0.0, _reserved["usd"] - getattr(_mine, "usd", 0.0))
        _mine.usd = 0.0


# ---------------------------------------------------------------- approval

def approval_loop(model, thread, team):
    """Returns (verdict, quote) once approved, or (None, quote) if rejected."""
    verdict, quote = decide(model, thread, meeting_tracker, team)
    while True:
        if verdict is None:
            return None, None
        over = not quote["within_budget"]
        console.print()
        if over:
            console.print(f"[red]The high estimate is over your budget cap (${BUDGET_USD:.2f}). "
                          "Edit the plan or raise BUDGET_USD in .env.[/red]")
            choice = console.input("[bold]\\[e]dit or \\[r]eject? [/bold]").strip().lower()
        else:
            choice = console.input("[bold]\\[a]pprove, \\[e]dit or \\[r]eject? [/bold]").strip().lower()

        if choice.startswith("a") and not over:
            say(thread, "You", "Approved. Go ahead.")
            return verdict, quote
        if choice.startswith("r"):
            say(thread, "You", "Rejected. Do not run anything.")
            return None, quote
        if choice.startswith("e"):
            change = console.input("[bold]What should change? [/bold]").strip()
            say(thread, "You", f"Change to the plan: {change}")
            verdict, quote = decide(model, thread, meeting_tracker, team)


# ---------------------------------------------------------------- execution

def run_assignment(model, verdict, team, a, earlier_results) -> dict:
    """One agent does its assignment. Runs in its own thread."""
    member = match_member(a.agent, team)
    agent = create_agent(
        model=model,
        tools=[list_tables, describe_table, run_sql],
        system_prompt=role_prompt(member) + " You are now EXECUTING the approved plan: run the queries "
                                            "you need with run_sql. Every query costs money: no repeats, "
                                            "no SELECT *.",
    )
    plan = "\n".join(f"{i}. {q}" for i, q in enumerate(verdict.sql_plan, 1))
    done = "\n\n".join(f"[{r['agent']}]: {r['result']}" for r in earlier_results) or "nothing yet"
    prompt = (
        f"Approved plan: {verdict.summary}\n\nPlanned SQL:\n{plan}\n\n"
        f"Your assignment: {a.task}\n\nResults from earlier waves:\n{done}\n\n"
        "Other agents may be working in parallel on other assignments: do only yours. "
        "Then reply in at most 150 words: what you ran and what you found, with the key numbers."
    )
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": prompt}]},
                              config={"recursion_limit": 20})
        exec_tracker.add_messages(member["name"], result["messages"])
        text = result["messages"][-1].text
    except Exception as e:   # one failing agent should not stop the others
        text = f"I could not finish: {type(e).__name__}: {e}"
    return {"agent": member["name"], "task": a.task, "wave": a.wave, "result": text}


def execute(model, thread, verdict, team) -> list[dict]:
    console.rule("Execution")
    athena_tools.GUARD, athena_tools.RELEASE = budget_guard, release_budget
    results = []
    try:
        for wave in sorted({a.wave for a in verdict.assignments}):
            if exec_spent() >= BUDGET_USD:
                say(thread, "Orchestrator", f"Budget cap reached. Skipping wave {wave} and later.")
                break
            group = [a for a in verdict.assignments if a.wave == wave]
            who = ", ".join(a.agent for a in group)
            say(thread, "Orchestrator",
                f"Wave {wave}: {who} " + ("start now, in parallel." if len(group) > 1 else "starts now."))

            earlier = list(results)
            with ThreadPoolExecutor(max_workers=len(group)) as pool:
                futures = [pool.submit(run_assignment, model, verdict, team, a, earlier) for a in group]
                for f in futures:                      # post each result as soon as it is ready
                    r = f.result()
                    results.append(r)
                    say(thread, f"{r['agent']} (done)", r["result"])
    finally:
        athena_tools.GUARD = athena_tools.RELEASE = None
        _reserved["usd"] = 0.0
    return results


def report(model, task, verdict, results, thread) -> str:
    work = "\n\n".join(f"[{r['agent']}] assignment: {r['task']}\nresult: {r['result']}" for r in results)
    reply = model.invoke([
        ("system", "You are the Orchestrator. Write the final report for the user in at most 250 words: "
                   "1) the answer to their task, with the key numbers, "
                   "2) who did what (one line per agent), "
                   "3) caveats or next steps. Use only the results given; do not invent numbers."),
        ("human", f"Task: {task}\n\nPlan: {verdict.summary}\n\nResults:\n{work}"),
    ])
    exec_tracker.add("Orchestrator", reply)
    say(thread, "Orchestrator", reply.text)
    return reply.text


def cost_summary(quote) -> dict:
    meeting = meeting_tracker.rows()[-1][3] or 0.0
    llm_exec = exec_tracker.rows()[-1][3] or 0.0
    a_lo, a_hi = quote["athena_usd"]
    e_lo, e_hi = quote["execution_usd"]

    t = Table(title="Cost: estimate vs actual")
    for col in ("", "Estimate", "Actual"):
        t.add_column(col, justify="left" if not col else "right")
    t.add_row("Meeting (LLM)", "-", f"${meeting:.4f}")
    t.add_row("Execution: Athena", f"${a_lo:.5f} to ${a_hi:.5f}", f"${athena_spend['usd']:.5f}")
    t.add_row("Execution: LLM agents", f"~${quote['llm_exec_usd']:.4f}", f"${llm_exec:.4f}")
    t.add_row("Execution total", f"${e_lo:.4f} to ${e_hi:.4f}", f"${llm_exec + athena_spend['usd']:.4f}")
    t.add_row("[bold]Everything[/bold]", "", f"[bold]${meeting + llm_exec + athena_spend['usd']:.4f}[/bold]")
    console.print(t)
    console.print(f"Athena: {athena_spend['queries']} queries, "
                  f"{athena_spend['bytes'] / 1024**2:.2f} MB scanned")
    return {"meeting_usd": meeting, "exec_llm_usd": llm_exec, "exec_athena_usd": athena_spend["usd"],
            "athena_queries": athena_spend["queries"], "athena_bytes": athena_spend["bytes"]}


# ---------------------------------------------------------------- one run

def run_task(model, task: str, front_desk_costs=None, echo: bool = True) -> dict:
    """Meeting -> approval -> execution -> report, for one task. Returns the record."""
    reset_costs()
    if front_desk_costs is not None:
        meeting_tracker.merge(front_desk_costs)

    thread, team = discuss(model, task, meeting_tracker, echo=echo)
    verdict, quote = approval_loop(model, thread, team)

    record = {"task": task, "model": MODEL, "budget_usd": BUDGET_USD, "team": team, "thread": thread,
              "verdict": verdict.model_dump() if verdict else None, "quote": quote}

    if verdict is None:
        show_costs(meeting_tracker, "What the meeting cost")
        record["actual_costs"] = {"meeting_usd": meeting_tracker.rows()[-1][3] or 0.0}
    else:
        results = execute(model, thread, verdict, team)
        record["results"] = results
        record["report"] = report(model, task, verdict, results, thread)
        show_costs(meeting_tracker, "Meeting cost by agent")
        show_costs(exec_tracker, "Execution LLM cost by agent")
        record["actual_costs"] = cost_summary(quote)

    console.print(f"Saved to {save(record)}")
    return record


# ---------------------------------------------------------------- the conversation

def main():
    model = make_model()
    history = []        # what was said and done so far: the front desk reads it
    chat = []           # display only
    first = " ".join(sys.argv[1:]).strip()

    console.print("[dim]Chat with the Orchestrator. Type 'exit' to stop.[/dim]")
    while True:
        message = first or console.input("\n[bold green]You:[/bold green] ").strip()
        first = ""
        if not message:
            continue
        if message.lower() in {"exit", "quit", "bye"}:
            break

        desk = CostTracker(MODEL)
        intent = understand(model, message, history, desk)
        remember(history, "user", message)

        if intent.kind != "new_task":
            say(chat, "Orchestrator", intent.reply)
            remember(history, "assistant", intent.reply)
            continue

        say(chat, "Orchestrator", intent.reply)
        remember(history, "assistant", intent.reply)
        record = run_task(model, intent.task, front_desk_costs=desk)
        remember_run(history, record)


if __name__ == "__main__":
    main()