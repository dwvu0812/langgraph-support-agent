"""Persistent memory: a SQLite-backed LangGraph checkpointer.

``SqliteSaver.from_conn_string`` is a context manager — the caller
holds it open for the lifetime of the process (the FastAPI lifespan
does this) and the graph writes every state update to the file, so a
conversation survives a server restart. Tests use an in-memory
checkpointer or a temp file instead.
"""

from __future__ import annotations

from langgraph.checkpoint.sqlite import SqliteSaver


def get_checkpointer(db_path: str):
    """Open (and create, if needed) the SQLite checkpointer."""
    return SqliteSaver.from_conn_string(db_path)
