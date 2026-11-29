#!/bin/sh
# Start the API. No build step is needed on first run: retrieval is
# BM25 over docs/ (in-process, no index to build) and the SQLite
# checkpointer file is created on first use.
set -e
exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}
