"""
The planning meeting.

  assemble_team()  The Orchestrator reads the task and the table schemas, and decides
                   which specialist roles are needed and how many (1 to MAX_AGENTS).
  discuss()        The Orchestrator introduces the team and opens a shared thread;
                   the specialists give their opinions over MEETING_ROUNDS rounds.
  decide()         The Orchestrator gives the verdict: who does what, which work can
                   run in parallel (waves), and the planned SQL. Then the Cost agent
                   posts a quote.

The meeting only reads METADATA (table names, columns): no query runs here.

Meeting only:  python -m orchestrator.meeting "your task"
Full flow:     python cli.py "your task"   or the web UI: python app.py
"""
import difflib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from rich.align import Align
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from orchestrator.athena_tools import describe_table, list_tables
from orchestrator.cost import CostTracker
from orchestrator.estimator import cost_agent_turn

MODEL = os.environ.get("MODEL", "anthropic:claude-haiku-5-5")
ROUNDS = int(os.environ.get("MEETING_ROUNDS", "2"))   # every round costs tokens
MAX_AGENTS = int(os.environ.get("MAX_AGENTS", "4"))    # every agent costs tokens in every round

console = Console()

# Always present, never picked by the Orchestrator
RESERVED = {"you", "orchestrator", "cost agent"}

# Used only if the Orchestrator fails to produce a team
DEFAULT_TEAM = [
    {"name": "Data engineer",
     "focus": "Which tables, columns and filters to use, and how to scan as little data as possible.",
     "why": "Default role."},
    {"name": "Analyst",
     "focus": "Which metrics, groupings and comparisons answer the question, and what could mislead.",
     "why": "Default role."},
]

# Colours for the terminal; the web UI has its own palette
PALETTE = ["blue", "magenta", "bright_green", "bright_red", "bright_blue", "bright_magenta"]
COLORS = {"You": "green", "Orchestrator": "cyan", "Cost agent": "yellow"}


# ---------------------------------------------------------------- structured outputs

class Role(BaseModel):
    name: str = Field(description="Short job title, 1-3 words, unique, e.g. 'Delivery analyst'")
    focus: str = Field(description="What this specialist looks at, in 1-2 sentences")
    why: str = Field(description="Why this task needs this role, in one sentence")


class TeamPlan(BaseModel):
    roles: list[Role] = Field(description="The specialists for this task, fewest that cover it")
    reasoning: str = Field(description="One sentence: why this team size")


class Assignment(BaseModel):
    agent: str = Field(description="The name of one team member, exactly as written in the team list")
    task: str = Field(description="What this agent will do, in one or two sentences")
    wave: int = Field(default=1, description="1 = can start right away. 2 = needs the results of wave 1. "
                                             "Same wave = runs in parallel.")


class Verdict(BaseModel):
    summary: str = Field(description="The agreed plan in 2-4 sentences")
    assignments: list[Assignment]
    sql_plan: list[str] = Field(description="The Athena SQL queries the team plans to run, in order")
    open_questions: list[str] = Field(default_factory=list, description="Anything the user should decide")


# ---------------------------------------------------------------- helpers

def render(thread) -> str:
    return "\n\n".join(f"[{m['speaker']}]: {m['text']}" for m in thread)


# Functions called with (speaker, text) for every message: the web UI listens here.
LISTENERS = []


def say(thread, speaker: str, text: str) -> None:
    thread.append({"speaker": speaker, "text": text})
    for listener in LISTENERS:
        listener(speaker, text)
    base = speaker.removesuffix(" (done)")
    panel = Panel(text, title=speaker, title_align="left", border_style=COLORS.get(base, "white"), width=80)
    console.print(Align.right(panel) if speaker == "You" else panel)


def make_model():
    return init_chat_model(MODEL, max_tokens=1500)


def show_costs(tracker, title: str) -> None:
    table = Table(title=title)
    for col in ("Agent", "Tokens in", "Tokens out", "USD"):
        table.add_column(col, justify="left" if col == "Agent" else "right")
    for agent, tin, tout, usd in tracker.rows():
        table.add_row(agent, f"{tin:,}", f"{tout:,}", f"${usd:.4f}" if usd is not None else "n/a")
    console.print(table)


def save(record: dict) -> Path:
    Path("meetings").mkdir(exist_ok=True)
    path = Path("meetings") / f"meeting-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(record, indent=2, default=str))
    return path


def schema_overview(max_tables: int = 15) -> str:
    """Table names and columns, read from the catalog (free, no data scanned)."""
    names = [t.strip() for t in list_tables.invoke({}).split(",") if t.strip()]
    parts = [f"Table {n}:\n{describe_table.invoke({'table': n})}" for n in names[:max_tables]]
    return "\n\n".join(parts) or "No tables found."


def role_prompt(role: dict) -> str:
    return (f"You are the {role['name']} in a team doing an analytics task on AWS Athena. "
            f"Your focus: {role['focus']} "
            "Athena bills $5 per TB scanned, so think about reading as little data as possible. "
            "Be concrete: table names, columns, filters, metrics.")


# ---------------------------------------------------------------- the team

def assemble_team(model, task: str, tracker) -> list[dict]:
    """The Orchestrator decides which roles this task needs, and how many."""
    planner = model.with_structured_output(TeamPlan, include_raw=True)
    out = planner.invoke([
        ("system",
         "You are the Orchestrator of a data team on AWS Athena. Before the planning meeting, "
         "decide which specialists this task needs. Rules:\n"
         f"- Between 1 and {MAX_AGENTS} specialists. Fewer is better: every extra agent adds cost "
         "to every round of the meeting. A simple question needs 1 or 2.\n"
         "- Pick roles that fit THIS task and THIS data (e.g. 'Menu profitability analyst', "
         "'Delivery operations analyst', 'Data engineer', 'Statistician'), not generic duplicates.\n"
         "- Each role must bring something different. If two roles would say the same thing, merge them.\n"
         "- Do not include an Orchestrator or a Cost agent: they are always present."),
        ("human", f"Task: {task}\n\nAvailable data:\n{schema_overview()}"),
    ])
    tracker.add("Orchestrator", out["raw"])
    plan = out["parsed"]
    if plan is None or not plan.roles:
        return [dict(r) for r in DEFAULT_TEAM]

    team, seen = [], set()
    for r in plan.roles:
        name = r.name.strip()
        if not name or name.lower() in RESERVED or name.lower() in seen:
            continue
        seen.add(name.lower())
        team.append({"name": name, "focus": r.focus.strip(), "why": r.why.strip()})
    team = team[:MAX_AGENTS] or [dict(r) for r in DEFAULT_TEAM]

    for i, member in enumerate(team):
        member["color"] = PALETTE[i % len(PALETTE)]
        COLORS[member["name"]] = member["color"]
    return team


def match_member(name: str, team: list[dict]) -> dict:
    """Map a name from the verdict to a team member (the model may change case or wording)."""
    by_lower = {m["name"].lower(): m for m in team}
    if name.strip().lower() in by_lower:
        return by_lower[name.strip().lower()]
    close = difflib.get_close_matches(name.strip().lower(), list(by_lower), n=1, cutoff=0.4)
    return by_lower[close[0]] if close else team[0]


# ---------------------------------------------------------------- the meeting

def specialist_turn(agent, name: str, thread, round_no: int, tracker) -> str:
    if round_no == 1:
        ask = "Give your opinion on how to do this task, from your role's point of view."
    else:
        ask = ("React to the others: agree, disagree, or add what is missing. "
               "Do not repeat what was already said.")
    prompt = (
        f"Planning meeting thread so far:\n\n{render(thread)}\n\n"
        f"You are the {name}. Round {round_no} of {ROUNDS}. {ask} "
        "You may look at table metadata with your tools. Do not write long SQL here. "
        "Answer in at most 120 words, as a chat message."
    )
    result = agent.invoke({"messages": [{"role": "user", "content": prompt}]},
                          config={"recursion_limit": 10})
    tracker.add_messages(name, result["messages"])
    return result["messages"][-1].text


def discuss(model, task: str, tracker, on_team=None, echo: bool = True) -> tuple[list, list[dict]]:
    """Returns (thread, team). on_team(team) is called once the team is known.
    echo=False puts the task in the thread without showing it again (the chat already shows it)."""
    thread = []
    console.rule(f"Planning meeting  ·  model {MODEL}")
    if echo:
        say(thread, "You", task)
    else:
        thread.append({"speaker": "You", "text": task})

    team = assemble_team(model, task, tracker)
    if on_team:
        on_team(team)
    names = ", ".join(m["name"] for m in team)

    opening = model.invoke([
        ("system", f"You are the Orchestrator of a planning meeting. Your team: {names}. "
                   "You run the meeting and later assign the work."),
        ("human", f"Task from the user: {task}\n\n"
                  "Open the meeting in at most 60 words: restate the goal and ask each specialist "
                  "by name for their view."),
    ])
    tracker.add("Orchestrator", opening)
    lineup = "\n".join(f"• {m['name']}: {m['why']}" for m in team)
    say(thread, "Orchestrator", f"I've put together a team of {len(team)}:\n{lineup}\n\n{opening.text}")

    agents = {m["name"]: create_agent(model=model, tools=[list_tables, describe_table],
                                      system_prompt=role_prompt(m)) for m in team}
    for round_no in range(1, ROUNDS + 1):
        for name, agent in agents.items():
            say(thread, name, specialist_turn(agent, name, thread, round_no, tracker))
    return thread, team


def decide(model, thread, tracker, team):
    """Verdict + cost quote. Returns (verdict, quote); verdict is None if it failed."""
    names = ", ".join(m["name"] for m in team)
    judge = model.with_structured_output(Verdict, include_raw=True)
    out = judge.invoke([
        ("system", "You are the Orchestrator. Read the meeting and decide the plan. "
                   "If the user asked for changes at the end of the thread, follow them. "
                   f"Assign the work only to these team members, using their exact names: {names}. "
                   "Not everyone needs work. Put independent work in the same wave so it runs in "
                   "parallel; put work that needs earlier results in a later wave. "
                   "Write the SQL plan in Athena (Trino) SQL against the tables discussed; "
                   "prefer aggregated queries that scan little data."),
        ("human", render(thread)),
    ])
    tracker.add("Orchestrator", out["raw"])
    verdict = out["parsed"]
    if verdict is None:
        console.print(f"[red]Could not parse the verdict: {out.get('parsing_error')}[/red]")
        return None, None

    for a in verdict.assignments:           # keep names consistent with the team
        a.agent = match_member(a.agent, team)["name"]
        a.wave = max(1, a.wave)

    lines = [verdict.summary, ""]
    for wave in sorted({a.wave for a in verdict.assignments}):
        group = [a for a in verdict.assignments if a.wave == wave]
        label = "in parallel" if len(group) > 1 else ""
        lines.append(f"Wave {wave} {label}".rstrip() + ":")
        lines += [f"• {a.agent}: {a.task}" for a in group]
    if verdict.open_questions:
        lines += ["", "Questions for you:"] + [f"? {q}" for q in verdict.open_questions]
    lines += ["", "Planned SQL:"] + [f"{i}. {q}" for i, q in enumerate(verdict.sql_plan, 1)]
    say(thread, "Orchestrator", "\n".join(lines))

    message, quote = cost_agent_turn(model, verdict, tracker)
    say(thread, "Cost agent", message)
    return verdict, quote


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or "Which branch makes the most revenue, and how did it change?"
    tracker = CostTracker(MODEL)
    model = make_model()
    thread, team = discuss(model, task, tracker)
    verdict, quote = decide(model, thread, tracker, team)
    show_costs(tracker, "What this meeting cost")
    path = save({"task": task, "model": MODEL, "team": team, "thread": thread,
                 "verdict": verdict.model_dump() if verdict else None, "quote": quote,
                 "meeting_costs": tracker.rows()})
    console.print(f"Saved to {path}")