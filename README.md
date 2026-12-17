# Agent Orchestrator for data analytics

AI agents hold a planning meeting about your data task, in a chat like a group conversation. They agree on a plan, quote you what it will cost, and run it only after you approve.

![Chat UI](docs/image.png)

On big data, a careless query costs real money, so this project quotes the cost before anything runs, the way a sprint planning estimates the work.

## How it works

```mermaid
flowchart LR
    U[You: send a message] --> F{Front desk: what do you mean?}
    F -- "thanks / chat" --> FR[Short reply, no work]
    F -- "question about the last run" --> FM[Answer from memory, no new queries]
    F -- "too vague" --> FQ[Ask one clarifying question]
    F -- "new analysis" --> T[Orchestrator picks the team<br/>which roles, how many]
    T --> D[Specialists discuss<br/>metadata only, no data read]
    D --> V[Verdict: who does what, in which wave<br/>+ planned SQL]
    V --> C[Cost agent: quote before running]
    C --> A{You: approve / edit / reject}
    A -- edit --> V
    A -- approve --> E[Agents execute, parallel within a wave,<br/>under a hard budget cap]
    E --> R[Report: answer, who did what,<br/>actual cost vs estimate]
```

0. **Understanding.** Every message first goes to a front desk, like a human team lead would read it. "Well done" gets a thank-you, not a meeting. "Which agent found that?" is answered from memory of the last run. "Check the data" gets one clarifying question. Only a real request for new analysis starts the steps below, and a follow-up like "now do the same for Lyon" is rewritten into a full task first.
![Understanding](docs/image-1.png)

1. **Team.** The Orchestrator reads your task and the table schemas, then decides which specialists are needed and how many (1 to `MAX_AGENTS`). A question about delivery delays might get a *Delivery operations analyst* and a *Customer insight analyst*; a simple question might get one agent.
![Orchestrator](docs/image-2.png)

2. **Meeting.** The specialists give their views in a shared thread over a set number of rounds. In this phase they can only read table metadata.
3. **Verdict.** The Orchestrator assigns the work and groups it into **waves**. Work in the same wave runs in parallel; a later wave waits for the results of earlier ones. It also writes the SQL plan.
![Final report](docs/image-3.png)

4. **Quote.** The Cost agent estimates what the plan will scan and cost, before anything runs.
5. **Approval.** You approve, edit the plan in plain words, or reject it. Approve is blocked if the quote is over budget.
6. **Execution.** Agents run wave by wave, in parallel within a wave. Before every query, the code checks the budget cap.
7. **Report.** The answer, who did what, and estimate against actual cost, per agent.

## Features

- **Understands before acting.** Praise, small talk, questions about past work and vague requests never start a paid meeting.
- **A real conversation.** The chat remembers earlier runs, so you can ask follow-ups.
- **The AI picks the team.** Roles and team size fit each task, capped by `MAX_AGENTS` to control cost.
- **Parallel work.** Independent assignments run at the same time.
- **Live chat UI:** the meeting streams into a WhatsApp-style chat in the browser, and you decide with buttons.
- **Cost quote before running.** The meeting's own token cost, plus an estimate for execution (Athena scan plus LLM agents).
- **Hard budget cap.** Enforced in code, not in the prompt. Each running query reserves its worst-case cost, so parallel agents can't overspend together. A query that could go over the cap is refused.
- **Read-only SQL.** Agents can only run `SELECT`, `WITH`, `SHOW` and `DESCRIBE`, one statement at a time.
- **Swappable model.** Any model that LangChain supports, through one line in `.env`.
- **Every run saved as JSON:** the thread, verdict, quote, results and costs.

## How the cost estimate works

The numbers are computed in code; the LLM only comments on them.

1. Each planned query is parsed with [sqlglot](https://github.com/tobymao/sqlglot) to find its tables and columns.
2. Table sizes come from an S3 listing, which reads no data.
3. Athena bills $5 per TB scanned, with a 10 MB minimum per query. Parquet is columnar, so:
   - **low** = table size × (columns used ÷ all columns)
   - **high** = full table size (no partition pruning)
4. The LLM part of execution is a rough token estimate. Compare it with the actual figures after a few runs and adjust `EXEC_TOKENS_*` in `orchestrator/estimator.py`.

## Tech stack

| Part | Used |
|---|---|
| Agents | [LangChain](https://python.langchain.com) (`create_agent`, tools, structured output) |
| Model | Claude via the Anthropic API (Haiku for development, Opus for real runs) |
| Data | Amazon S3 (Parquet) + Athena + Glue Data Catalog, through [AWS SDK for pandas](https://github.com/aws/aws-sdk-pandas) |
| Web UI | FastAPI + WebSockets, a single HTML page with no build step |
| Terminal UI | [rich](https://github.com/Textualize/rich) |

## Project structure

```
agent-orchestrator/
├── app.py                    # web chat UI      ->  python app.py
├── cli.py                    # terminal version ->  python cli.py "task"
├── static/index.html         # the chat page
├── orchestrator/
│   ├── athena_tools.py       # list_tables, describe_table, run_sql (read-only, budget guard)
│   ├── front_desk.py         # understand each message: chat, question, unclear or new task
│   ├── meeting.py            # team selection, the discussion, the verdict (waves)
│   ├── estimator.py          # cost agent: quote before running
│   ├── run.py                # approval, parallel execution, report, estimate vs actual
│   └── cost.py               # token cost per agent, model prices
├── scripts/
│   ├── create_sample_data.py # small sample dataset in S3 + Athena test
│   ├── create_restaurant_data.py # restaurant demo dataset (see examples/restaurant_demo.md)
│   └── single_agent.py       # one agent, no meeting (testing the tools)
└── examples/                 # saved runs
```

## Setup

You need Python 3.11+, an AWS account and an Anthropic API key.

**1. AWS**
- Pick one region and use it throughout. This README uses `eu-west-3`.
- Create an S3 bucket.
- Create an IAM user with Athena and S3 access, and an access key for it. Then run `aws configure`.
- Recommended: in **Athena → Workgroups → primary → Execution controls → Edit controls**, set **Data scanned limit** to 1 GB. Also create a budget alert in **Billing → Budgets**.

**2. Project**
```bash
git clone https://github.com/<you>/agent-orchestrator.git
cd agent-orchestrator
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then fill in your key and bucket
```

**3. Sample data**
```bash
python scripts/create_sample_data.py
```
It should print a small table with two plans and a cost line.

## Run

```bash
python app.py                      # then open http://127.0.0.1:8000
# or
python cli.py                      # chat in the terminal; type "exit" to stop
```

Settings in `.env`:

| Variable | Default | What it does |
|---|---|---|
| `MODEL` | `anthropic:claude-haiku-5-5` | Model for all agents |
| `MAX_AGENTS` | `4` | Most specialists the Orchestrator may pick for one task |
| `MEETING_ROUNDS` | `2` | Discussion rounds; each round adds a turn per specialist |
| `BUDGET_USD` | `1.00` | Hard cap for the execution phase |
| `S3_BUCKET`, `ATHENA_DB`, `ATHENA_WORKGROUP` | | Where the data lives |

## What it costs

- **Meeting:** LLM tokens only. Every turn re-reads the whole thread, so more agents and more rounds cost more. `MAX_AGENTS` and `MEETING_ROUNDS` are your two cost levers.
- **Execution:** Athena scans plus the agents' tokens. On the small sample dataset, every query hits Athena's 10 MB minimum.
- Each run prints the actual cost, per agent, next to the estimate.

Model prices are in `orchestrator/cost.py`. Check them against your provider's current pricing.

## Limitations

- One meeting at a time per server (cost counters are per process).
- The conversation lives in the browser tab: reloading the page starts a new one.
- The front desk is an AI judgment, so it can misread a message. When unsure it is told to ask, not start.
- AWS Athena only for now.
- The execution estimate's LLM part is a rough guess until you calibrate it on your own runs.
- The estimate ignores partition pruning, so the high figure is an upper bound.

## Roadmap

- More platforms behind the same tools: BigQuery (its dry run returns exact bytes), Databricks, Snowflake
- Calibrate estimates from past runs (query history)
- A reviewer agent that checks results before the report
- Several meetings at once
- Let the user add or remove a team member before the meeting starts