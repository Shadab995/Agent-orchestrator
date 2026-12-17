"""
Web chat UI.

A small FastAPI server. The browser keeps one WebSocket open per conversation.
Every message first goes to the front desk, which decides: reply, answer from memory,
ask a question, or start a planning meeting. Meeting messages stream live; when the
quote is ready, the page shows Approve / Edit / Reject and sends your decision back.

The agents run in a background thread (they are normal blocking Python code);
messages go to the browser through a queue.

Run:
    python app.py
Then open http://127.0.0.1:8000
"""
import asyncio
import queue
import threading
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from orchestrator import athena_tools, meeting, run
from orchestrator.cost import CostTracker
from orchestrator.estimator import BUDGET_USD
from orchestrator.front_desk import remember, remember_run, understand

app = FastAPI()
STATIC = Path(__file__).parent / "static"
one_at_a_time = threading.Lock()   # one message handled at a time: costs and the budget guard are per process
DECISION_TIMEOUT = 30 * 60          # seconds to wait for Approve/Edit/Reject


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


# ---------------------------------------------------------------- one session (runs in a thread)

def web_approval(model, thread, team, emit, inbox):
    """Same as run.approval_loop, but the decision comes from the browser."""
    verdict, quote = meeting.decide(model, thread, run.meeting_tracker, team)
    while True:
        if verdict is None:
            return None, None
        emit({"type": "ask", "within_budget": quote["within_budget"], "budget": BUDGET_USD})
        emit({"type": "status", "text": "Waiting for your decision"})
        try:
            msg = inbox.get(timeout=DECISION_TIMEOUT)
        except queue.Empty:
            msg = {"choice": "reject"}
        choice = msg.get("choice")

        if choice == "approve" and quote["within_budget"]:
            meeting.say(thread, "You", "Approved. Go ahead.")
            return verdict, quote
        if choice == "edit" and msg.get("text", "").strip():
            meeting.say(thread, "You", f"Change to the plan: {msg['text'].strip()}")
            emit({"type": "status", "text": "Orchestrator is revising the plan…"})
            verdict, quote = meeting.decide(model, thread, run.meeting_tracker, team)
            continue
        meeting.say(thread, "You", "Rejected. Do not run anything.")
        return None, quote


def cost_event(quote) -> dict:
    meeting_usd = run.meeting_tracker.rows()[-1][3] or 0.0
    llm_exec = run.exec_tracker.rows()[-1][3] or 0.0
    athena = athena_tools.athena_spend["usd"]
    ev = {"type": "costs", "meeting_usd": meeting_usd, "exec_llm_usd": llm_exec,
          "exec_athena_usd": athena, "total_usd": meeting_usd + llm_exec + athena,
          "athena_queries": athena_tools.athena_spend["queries"],
          "by_agent": [{"phase": "meeting", "agent": a, "tokens_in": i, "tokens_out": o, "usd": u}
                       for a, i, o, u in run.meeting_tracker.rows()[:-1]]
                    + [{"phase": "execution", "agent": a, "tokens_in": i, "tokens_out": o, "usd": u}
                       for a, i, o, u in run.exec_tracker.rows()[:-1]]}
    if quote:
        ev["estimate"] = {"athena": quote["athena_usd"], "llm_exec": quote["llm_exec_usd"],
                          "execution": quote["execution_usd"]}
    return ev


def run_session(model, task: str, emit, inbox, front_desk_costs) -> dict:
    """One full run: meeting -> approval -> execution -> report. Returns the record."""
    run.reset_costs()
    run.meeting_tracker.merge(front_desk_costs)
    emit({"type": "status", "text": "Orchestrator is choosing the team…"})

    def on_team(team):
        emit({"type": "team", "members": [{"name": m["name"], "why": m["why"]} for m in team]})
        emit({"type": "status", "text": f"{len(team)} agents are discussing…"})

    thread, team = meeting.discuss(model, task, run.meeting_tracker, on_team=on_team, echo=False)

    emit({"type": "status", "text": "Orchestrator is deciding…"})
    verdict, quote = web_approval(model, thread, team, emit, inbox)
    record = {"task": task, "model": meeting.MODEL, "budget_usd": BUDGET_USD, "team": team,
              "thread": thread, "verdict": verdict.model_dump() if verdict else None, "quote": quote}

    if verdict is not None:
        emit({"type": "status", "text": "Agents are executing…"})
        results = run.execute(model, thread, verdict, team)
        emit({"type": "status", "text": "Orchestrator is writing the report…"})
        record["results"] = results
        record["report"] = run.report(model, task, verdict, results, thread)

    costs = cost_event(quote)
    record["actual_costs"] = costs
    emit(costs)
    record["saved"] = str(meeting.save(record))
    return record


def handle_message(text: str, convo: dict, emit, inbox) -> None:
    """Every message goes through the front desk first. Runs in a worker thread."""
    if not one_at_a_time.acquire(blocking=False):
        emit({"type": "error", "text": "The team is busy with another meeting. Try again in a moment."})
        emit({"type": "done"})
        return

    listener = lambda speaker, msg: emit({"type": "message", "speaker": speaker, "text": msg})
    meeting.LISTENERS.append(listener)
    try:
        if convo["model"] is None:
            convo["model"] = meeting.make_model()
        model = convo["model"]
        meeting.say(convo["chat"], "You", text)
        emit({"type": "status", "text": "Orchestrator is reading your message…"})

        desk = CostTracker(meeting.MODEL)
        intent = understand(model, text, convo["history"], desk)
        remember(convo["history"], "user", text)
        meeting.say(convo["chat"], "Orchestrator", intent.reply)
        remember(convo["history"], "assistant", intent.reply)

        if intent.kind == "new_task":
            record = run_session(model, intent.task, emit, inbox, desk)
            remember_run(convo["history"], record)
            emit({"type": "done", "saved": record["saved"]})
        else:
            emit({"type": "done"})
    except Exception as e:
        emit({"type": "error", "text": f"{type(e).__name__}: {e}"})
        emit({"type": "done"})
    finally:
        meeting.LISTENERS.remove(listener)
        athena_tools.GUARD = athena_tools.RELEASE = None
        one_at_a_time.release()


# ---------------------------------------------------------------- websocket

@app.websocket("/ws")
async def ws(websocket: WebSocket):
    """One connection = one conversation (one browser tab). It stays open between messages."""
    await websocket.accept()
    loop = asyncio.get_running_loop()
    outbox: asyncio.Queue = asyncio.Queue()   # events to the browser
    messages: asyncio.Queue = asyncio.Queue() # new chat messages from the browser
    inbox: queue.Queue = queue.Queue()        # Approve/Edit/Reject decisions, read by the worker
    emit = lambda event: loop.call_soon_threadsafe(outbox.put_nowait, event)
    convo = {"model": None, "history": [], "chat": []}

    async def receive():
        try:
            while True:
                msg = await websocket.receive_json()
                if msg.get("type") == "decision":
                    inbox.put(msg)
                else:
                    await messages.put(msg)
        except (WebSocketDisconnect, RuntimeError):
            inbox.put({"choice": "reject"})   # tab closed during a decision: run nothing
            await messages.put(None)

    async def send():
        while True:
            event = await outbox.get()
            try:
                await websocket.send_json(event)
            except Exception:
                return

    receiver = asyncio.create_task(receive())
    sender = asyncio.create_task(send())
    try:
        while True:
            msg = await messages.get()
            if msg is None:
                break
            text = (msg.get("text") or "").strip()
            if text:
                await loop.run_in_executor(None, handle_message, text, convo, emit, inbox)
    finally:
        receiver.cancel()
        await asyncio.sleep(0.1)   # let the last events go out
        sender.cancel()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)