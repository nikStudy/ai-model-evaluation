"""
Text-to-SQL Deep Agent (Chinook)
=================================
A natural-language -> SQL -> result -> summary agent built directly on
LangChain's agent framework (`langchain.agents.create_agent`, which compiles
to a LangGraph `CompiledStateGraph` under the hood) — a tool-calling loop
over schema-inspection and SQL-execution tools, no extra framework layer.

This module has NO hardcoded database path or model name — both are
required arguments to `create_sql_deep_agent(model, db_path)`, so the
caller (e.g. the evaluation notebook) is the single source of truth for
which database and which LLM to use.

Usage
-----
    from agent import create_sql_deep_agent, run_query

    agent = create_sql_deep_agent(model="groq:qwen/qwen3-32b", db_path="chinook_sample.db")
    result = run_query(agent, "What are the top 5 best-selling artists?")
    print(result["summary"])
    print(result["sql"])
    print(result["result"])

CLI
---
    python agent.py "How many customers are from Canada?" \\
        --model groq:qwen/qwen3-32b --db-path chinook_sample.db

Environment variables
----------------------
    (model-provider API key, e.g. GROQ_API_KEY / ANTHROPIC_API_KEY / OPENAI_API_KEY)
    LANGCHAIN_TRACING_V2  "true" to enable LangSmith tracing (optional)
    LANGCHAIN_API_KEY     LangSmith API key (optional, needed for tracing)
    LANGCHAIN_PROJECT     LangSmith project name (optional)
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from typing import Any

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool

SYSTEM_PROMPT = """You are a careful data analyst agent that answers questions about a \
digital music store (the Chinook database) by writing and running SQL.

Workflow for every question:
1. Call `list_tables` if you are not already sure of the schema.
2. Call `get_schema` on the tables you plan to use, to check exact column names \
and foreign keys before writing SQL. Never guess column names.
3. Write a single SQLite SELECT query and run it with `execute_sql`.
4. If the query errors, read the error message, fix the query, and try again \
(up to 3 attempts).
5. If the question cannot be answered with the available schema (e.g. it asks \
about data that doesn't exist in this database), say so plainly instead of \
inventing a query or a number.
6. Once you have a correct result, write a short natural-language answer that \
directly answers the user's question, grounded only in the rows you retrieved. \
Do not restate the raw SQL in your final answer unless asked.

Only run read-only SELECT queries. Never modify data (no INSERT/UPDATE/DELETE/DROP).
"""


def _build_sql_tools(db_path: str):
    """Build the list_tables / get_schema / execute_sql tools bound to a
    specific sqlite database path. Each agent instance gets its own set of
    tools closed over `db_path`, so nothing in this module hardcodes a
    database location."""

    def _get_connection() -> sqlite3.Connection:
        return sqlite3.connect(db_path)

    def list_tables() -> str:
        """List all tables available in the database."""
        con = _get_connection()
        try:
            cur = con.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
            tables = [r[0] for r in cur.fetchall()]
            return json.dumps(tables)
        finally:
            con.close()

    def get_schema(table_names: str) -> str:
        """Get the CREATE TABLE statement(s) for one or more tables.

        Args:
            table_names: Comma-separated table names, e.g. "Invoice,Customer".
        """
        con = _get_connection()
        try:
            cur = con.cursor()
            names = [t.strip() for t in table_names.split(",") if t.strip()]
            schemas = []
            for name in names:
                cur.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name=?;",
                    (name,),
                )
                row = cur.fetchone()
                schemas.append(row[0] if row else f"-- table '{name}' not found")
            return "\n\n".join(schemas)
        finally:
            con.close()

    def execute_sql(query: str) -> str:
        """Execute a read-only SQLite SELECT query against the database and
        return the results as JSON: {"columns": [...], "rows": [[...], ...]}.
        Only SELECT statements are allowed. Returns an error message string
        (not JSON) if the query fails or is not a SELECT.

        Args:
            query: A single SQLite SELECT statement.
        """
        stripped = query.strip().rstrip(";")
        if not stripped.lower().startswith("select"):
            return "Error: only SELECT statements are allowed."
        con = _get_connection()
        try:
            cur = con.cursor()
            cur.execute(stripped)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall()
            # Cap rows returned to the agent to keep context small.
            preview_rows = rows[:200]
            return json.dumps(
                {"columns": cols, "rows": preview_rows, "row_count": len(rows)},
                default=str,
            )
        except sqlite3.Error as e:
            return f"SQL error: {e}"
        finally:
            con.close()

    return [tool(list_tables), tool(get_schema), tool(execute_sql)]


def create_sql_deep_agent(model: str, db_path: str):
    """Build the text-to-SQL deep agent.

    Args:
        model: required LangChain chat-model string, e.g.
            "groq:qwen/qwen3-32b", "anthropic:claude-sonnet-4-6",
            "openai:gpt-5.4" (any provider:model string supported by
            `langchain.chat_models.init_chat_model`).
        db_path: required path to the sqlite database file the agent's
            SQL tools should query.
    """
    chat_model = init_chat_model(model)
    tools = _build_sql_tools(db_path)
    agent = create_agent(
        model=chat_model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        name="chinook-sql-agent",
    )
    return agent


def _extract_last_execute_sql_call(messages: list) -> tuple[str | None, dict | None]:
    """Walk the message list backwards to find the last execute_sql tool
    call and its parsed result, for eval logging."""
    last_sql, last_result = None, None
    for msg in messages:
        tool_calls = getattr(msg, "tool_calls", None) or []
        for call in tool_calls:
            if call.get("name") == "execute_sql":
                last_sql = call.get("args", {}).get("query")
    for msg in messages:
        if getattr(msg, "name", None) == "execute_sql":
            content = getattr(msg, "content", "")
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict) and "rows" in parsed:
                    last_result = parsed
            except (json.JSONDecodeError, TypeError):
                pass
    return last_sql, last_result


def run_query(agent, question: str) -> dict[str, Any]:
    """Run one natural-language question through the agent and return a
    structured dict useful both for CLI printing and for evaluation:
        {
          "question": str,
          "summary": str,          # agent's final natural-language answer
          "sql": str | None,       # last SQL it executed (best-effort)
          "result": dict | None,   # {"columns", "rows", "row_count"}
          "tool_calls": int,       # count, for efficiency metrics
          "messages": [...]        # full message list (for tracing/debug)
        }
    """
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    messages = result["messages"]
    final_answer = messages[-1].content if messages else ""
    sql, sql_result = _extract_last_execute_sql_call(messages)
    tool_call_count = sum(
        len(getattr(m, "tool_calls", None) or []) for m in messages
    )
    return {
        "question": question,
        "summary": final_answer,
        "sql": sql,
        "result": sql_result,
        "tool_calls": tool_call_count,
        "messages": messages,
    }


def _parse_cli_args():
    parser = argparse.ArgumentParser(description="Ask the text-to-SQL deep agent a question.")
    parser.add_argument("question", nargs="+", help="Natural-language question")
    parser.add_argument("--model", required=True, help='e.g. "groq:qwen/qwen3-32b"')
    parser.add_argument("--db-path", required=True, help='e.g. "chinook_sample.db"')
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_cli_args()
    question = " ".join(args.question)
    sql_agent = create_sql_deep_agent(model=args.model, db_path=args.db_path)
    out = run_query(sql_agent, question)
    print("Q:", out["question"])
    print("SQL:", out["sql"])
    print("Answer:", out["summary"])
