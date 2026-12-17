"""
Terminal version: chat with the Orchestrator. A data task starts
meeting -> quote -> approve/edit/reject -> execution -> report.
Thanks, questions about the last run and vague messages get a reply instead.

Usage:
    python cli.py
    python cli.py "Why did ratings drop in Marseille this autumn?"
"""
from orchestrator.run import main

if __name__ == "__main__":
    main()