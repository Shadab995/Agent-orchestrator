"""
One analyst agent with Athena tools, no meeting. Handy for testing the tools.

Usage:
    python scripts/single_agent.py "Which plan has the highest churn rate?"
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `orchestrator` imports

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from orchestrator.athena_tools import athena_spend, describe_table, list_tables, run_sql
from orchestrator.cost import price_for

# Develop on a cheap model; switch MODEL in .env to Opus for the final runs.
MODEL = os.environ.get("MODEL", "anthropic:claude-haiku-5-5")

SYSTEM_PROMPT = """You are a careful data analyst working on AWS Athena.
1. Call list_tables, then describe_table before writing any SQL.
2. Write aggregated queries (GROUP BY, COUNT, SUM); never select raw rows in bulk.
3. Every query costs money: do not run the same query twice.
4. Finish with a short answer, the SQL you relied on, and any caveat."""


def main():
    question = " ".join(sys.argv[1:]) or "Which plan has the highest churn rate?"

    model = init_chat_model(MODEL, max_tokens=2000)
    agent = create_agent(
        model=model,
        tools=[list_tables, describe_table, run_sql],
        system_prompt=SYSTEM_PROMPT,
    )

    print(f"Model: {MODEL}\nQuestion: {question}\n")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": 15},  # stops a looping agent
    )

    # Print what the agent did, step by step (the start of the "chat thread")
    tokens_in = tokens_out = 0
    for msg in result["messages"]:
        if msg.type == "ai":
            usage = msg.usage_metadata or {}
            tokens_in += usage.get("input_tokens", 0)
            tokens_out += usage.get("output_tokens", 0)
            for call in msg.tool_calls:
                print(f"[agent -> {call['name']}] {call['args']}")
        elif msg.type == "tool":
            preview = msg.text if len(msg.text) < 400 else msg.text[:400] + " ..."
            print(f"[{msg.name} result]\n{preview}\n")

    print("=" * 60)
    print(result["messages"][-1].text)
    print("=" * 60)

    # Cost report
    price = price_for(MODEL)
    llm_cost = (tokens_in * price[0] + tokens_out * price[1]) / 1e6 if price else None
    print(f"LLM tokens: {tokens_in:,} in / {tokens_out:,} out", end="")
    print(f"  ->  ${llm_cost:.4f}" if llm_cost is not None else "  (no price set for this model)")
    print(f"Athena: {athena_spend['queries']} queries, "
          f"{athena_spend['bytes'] / 1024**2:.2f} MB scanned  ->  ${athena_spend['usd']:.6f}")


if __name__ == "__main__":
    main()
