"""
The front desk: understand a message BEFORE doing any work.

A human team lead does not call a meeting when you say "Well done". This step reads
each message, with the conversation so far, and decides what kind of message it is:

  chat            thanks, praise, greetings, small talk     -> short reply, no work
  about_last_run  a question about work already done        -> answer from memory, no new queries
  new_task        new analysis that needs the data          -> start a planning meeting
  unclear         maybe a task, but too vague to plan       -> ask one clarifying question

Only `new_task` costs real money (meeting + queries). The other three are one cheap
model call. Rule of thumb in the prompt: when in doubt, ask, don't start.
"""
from typing import Literal

from pydantic import BaseModel, Field

from orchestrator.athena_tools import list_tables

MAX_HISTORY_CHARS = 6000   # how much of the conversation the front desk re-reads


class Intent(BaseModel):
    kind: Literal["chat", "about_last_run", "new_task", "unclear"]
    reply: str = Field(description="What the Orchestrator says back to the user now")
    task: str = Field(default="", description="Only for new_task: the full, standalone task for the team")


FRONT_DESK_PROMPT = """You are the Orchestrator of a data analytics team, talking with the user in a chat.
A new message arrived. Before any work starts, understand what the user means, the way a
thoughtful human team lead would. Starting a planning meeting costs money, so only start one
when the user really asks for new analysis.

Choose `kind`:

- "chat": thanks, praise, greetings, small talk, reactions.
  Examples: "Well done", "great job", "thanks!", "ok", "cool", "hi", "you are fast".
  reply: one or two natural sentences, like a colleague would answer. Do not start work.

- "about_last_run": a question about work already done in THIS conversation: what an agent
  did, a number in the report, the cost, why a choice was made, which team members took part.
  Examples: "which agent found the delivery problem?", "how much did that cost?", "why only 2 agents?"
  reply: answer ONLY from the conversation history below. If the answer is not there, say so
  and offer to run a new analysis. Never invent numbers.

- "new_task": the user wants new analysis that needs querying the data, including follow-ups.
  Examples: "why did ratings drop in Marseille?", "now do the same for Lyon", "break that down by month".
  task: rewrite it as a complete task that makes sense on its own, using the history
  ("do the same for Lyon" -> "Why did customer ratings drop in Lyon this autumn?").
  reply: one short sentence saying what you will start.

- "unclear": it could be a task, but it is too vague to plan well.
  Examples: "check the data", "is it good?", "what about the other one?" with nothing to refer to.
  reply: ONE short question that offers 2 or 3 concrete options.

Rules:
- Praise or thanks is never a task, even right after a run.
- If the history already answers it, use "about_last_run", not "new_task".
- If the data below cannot answer the request at all, use "chat" and say what data is available.
- When torn between "new_task" and anything else, prefer asking ("unclear").

Tables available: {tables}

Conversation so far (oldest first):
{history}"""


# ---------------------------------------------------------------- memory of the conversation

def remember(history: list, role: str, text: str) -> None:
    history.append({"role": role, "text": text})


def remember_run(history: list, record: dict) -> None:
    """Keep a compact summary of a finished run, so later questions can be answered."""
    team = ", ".join(m["name"] for m in record.get("team") or [])
    lines = [f"Task: {record.get('task')}", f"Team: {team or 'none'}"]
    if record.get("verdict") is None:
        lines.append("Outcome: the plan was rejected, nothing ran.")
    for r in record.get("results") or []:
        lines.append(f"{r['agent']} did: {r['task']} -> {r['result'][:400]}")
    if record.get("report"):
        lines.append(f"Final report: {record['report'][:1500]}")
    costs = record.get("actual_costs") or {}
    if costs:
        lines.append(f"Cost: meeting ${costs.get('meeting_usd', 0):.4f}, execution LLM "
                     f"${costs.get('exec_llm_usd', 0):.4f}, Athena ${costs.get('exec_athena_usd', 0):.5f}")
    history.append({"role": "run", "text": "\n".join(lines)})


def history_text(history: list) -> str:
    out, size = [], 0
    for h in reversed(history):              # newest first, until the budget is used
        label = {"user": "User", "assistant": "Orchestrator", "run": "Finished run"}[h["role"]]
        piece = f"[{label}] {h['text']}"
        if size + len(piece) > MAX_HISTORY_CHARS:
            break
        out.append(piece)
        size += len(piece)
    return "\n\n".join(reversed(out)) or "(nothing yet: this is the first message)"


# ---------------------------------------------------------------- the decision

def understand(model, message: str, history: list, tracker=None) -> Intent:
    reader = model.with_structured_output(Intent, include_raw=True)
    out = reader.invoke([
        ("system", FRONT_DESK_PROMPT.format(tables=list_tables.invoke({}), history=history_text(history))),
        ("human", message),
    ])
    if tracker is not None:
        tracker.add("Orchestrator", out["raw"])
    intent = out["parsed"]
    if intent is None:                        # could not read the model's answer: ask, don't start
        return Intent(kind="unclear", reply="Sorry, I didn't quite get that. Is this a new analysis "
                                            "you want the team to run, or a question about the last one?")
    if intent.kind == "new_task" and not intent.task.strip():
        intent.task = message
    return intent