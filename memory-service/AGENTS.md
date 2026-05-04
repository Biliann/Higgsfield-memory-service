# AGENTS.md

## Project Purpose

This repository implements the Higgsfield AI Engineering Challenge memory service. It stores conversation turns, extracts structured durable memories, handles fact evolution, and returns high-quality recall context for an AI agent.

## Run Commands

```bash
docker compose up --build
```

The service listens on `http://localhost:8080`.

## Test Commands

```bash
pytest
```

For local Python execution, set `DATABASE_PATH` to a writable file if needed.

## Engineering Conventions

- Keep FastAPI route handlers thin.
- Put persistence in `src/db.py`.
- Put extraction in `src/extractor.py`.
- Put supersession and write orchestration in `src/memory_logic.py`.
- Put recall scoring and context assembly in `src/recall.py`.
- Use Pydantic models for all HTTP input/output and extraction validation.
- Use UUID strings for turn and memory IDs.
- Store timestamps as ISO-8601 strings.
- Keep SQLite FTS5 in sync when memories are inserted or deleted.
- Prefer readable deterministic logic over clever abstractions.
- Add tests for every behavior that affects isolation, persistence, or fact evolution.

## Do-Not Rules

- Do not store API keys in code.
- Do not hardcode a real NVIDIA key.
- Do not use background async extraction.
- Do not return raw message chunks as memories.
- Do not allow cross-user memory leakage.
- Do not add unnecessary external services.
- Do not skip tests or docs.

## Definition Of Done

- `docker compose up --build` starts the service on port `8080`.
- `/health` returns `200`.
- Smoke test from the challenge works.
- `/users/{user_id}/memories` shows structured memories.
- Fact evolution works for location and employment.
- Tests pass.
- README and CHANGELOG are complete.
