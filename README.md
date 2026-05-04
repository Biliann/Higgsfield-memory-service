# Higgsfield Memory Service

A Dockerized memory service for an AI agent. It stores raw conversation turns, extracts durable structured memories synchronously, handles evolving facts, and returns compact recall context with citations.

The service is intentionally small: FastAPI, SQLite, FTS5, Pydantic, optional NVIDIA NIM/Kimi extraction, and deterministic rule-based fallback extraction.

## Architecture

```mermaid
flowchart LR
  Client[AI agent or app] --> API[FastAPI HTTP API]
  API --> Auth[Optional bearer auth]
  API --> Extractor[Hybrid extractor]
  Extractor --> Kimi[NVIDIA NIM Kimi K2.5]
  Extractor --> Rules[Rule fallback]
  API --> Logic[Supersession logic]
  Logic --> SQLite[(SQLite /data/memory.db)]
  SQLite --> FTS[SQLite FTS5 index]
  API --> Recall[Hybrid recall scorer]
  Recall --> Client
```

## Backing Store

SQLite is enough for the challenge because the service is one deployable unit, needs persistence, and should be inspectable. The schema stores:

- `turns`: raw input turns for auditability.
- `memories`: structured facts, preferences, opinions, and events.
- `memory_fts`: an FTS5 index over structured memory text.

FTS5 gives transparent keyword recall without adding a vector database or extra service. Docker Compose mounts a named volume at `/data`, so `memory.db` survives container restarts and `docker compose down && docker compose up`.

## Extraction Pipeline

`POST /turns` extracts memories before returning `201`, so `/recall` and `/users/{user_id}/memories` are immediately consistent.

Extraction is hybrid:

1. If `USE_LLM_EXTRACTION=true` and `NVIDIA_API_KEY` is present, the service calls the OpenAI-compatible NVIDIA NIM endpoint using `NVIDIA_BASE_URL` and `NVIDIA_MODEL`.
2. The model is prompted to return strict JSON only, with `temperature=0`.
3. The JSON is parsed and validated with Pydantic.
4. If the model returns invalid JSON, the service retries once with a repair prompt.
5. If the API fails, times out upstream, returns invalid JSON twice, or the key is missing, deterministic rules run instead.

The fallback rules cover common challenge cases such as location, employment, pet names, answer style, scripting-language preference, opinions, and interviews.

Important: do not put real API keys in code. Use `.env` locally or environment variables in deployment.

## Recall Strategy

Recall is not vanilla cosine top-k. It combines:

- Active user memories.
- Session-scoped memories.
- FTS5 keyword hits.
- Recent turns from the same session.
- Cross-session user memories when `user_id` is provided.

Scoring is transparent:

- active memory: `+2.0`
- exact keyword overlap: `+2.0`
- FTS match: `+2.0`
- type priority: facts, preferences, events, then opinions
- confidence: `+confidence`
- recency bonus: up to `+0.5`
- same-session bonus: `+0.5`

Recall output is grouped for LLM consumption:

```text
## Known facts about this user
- Current location: Berlin. Previously lived in NYC.
- Employment: currently works at Notion. Previously worked at Stripe.

## Preferences and opinions
- Prefers concise, direct answers.

## Relevant recent context
- [2025-03-15] User mentioned moving from NYC to Berlin.
```

## Token Budget

The service approximates tokens as `len(text) / 4`. Context assembly stops when it approaches the requested `max_tokens` and allows only a small buffer, staying within about 20% of the budget.

## Fact Evolution

Mutable keys include `current_location`, `employment`, `job_title`, `preferred_answer_style`, `favorite_language`, `preferred_script_language`, `current_project`, and similar current-state facts.

When a new memory has the same user/key but a different value:

- the old memory is marked `active = false`
- the new memory is inserted as `active = true`
- the new memory points to the old one via `supersedes`
- the old memory remains inspectable through `/users/{user_id}/memories`

Example:

1. `I work at Stripe.`
2. `I joined Notion.`

Recall says the user currently works at Notion and previously worked at Stripe.

## Opinion Evolution Limitation

Opinions are treated as mutable when the same opinion key changes clearly. The service preserves history and usually marks the previous opinion inactive, but it does not attempt deep philosophical reconciliation of nuanced opinions. This is a deliberate simplification for inspectability.

## Failure Modes

- No data: `/recall` returns `{"context":"","citations":[]}`.
- Missing `NVIDIA_API_KEY`: rule-based extraction still works.
- Malformed input: FastAPI/Pydantic returns `422`; the server does not crash.
- Invalid LLM JSON: one repair attempt, then fallback rules.
- Slow or failed LLM: exception is logged and fallback rules run.
- Tool messages: stored as raw turn content; rule extraction ignores them.
- Auth disabled: if `MEMORY_AUTH_TOKEN` is empty, requests are allowed.
- Auth enabled: invalid or missing bearer token returns `401`.

## Run

```bash
cd memory-service
docker compose up --build
```

The API listens on `http://localhost:8080`.

If you do not have Docker yet, you can still read and test the code locally with Python once dependencies are installed. For the challenge demo, Docker is the intended path.

## Test

```bash
cd memory-service
pytest
```

## Smoke Tests

Health:

```bash
curl http://localhost:8080/health
```

Create a turn:

```bash
curl -X POST http://localhost:8080/turns \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "s1",
    "user_id": "u1",
    "messages": [{"role": "user", "content": "I just moved to Berlin from NYC."}],
    "timestamp": "2025-03-15T12:00:00Z",
    "metadata": {}
  }'
```

Recall:

```bash
curl -X POST http://localhost:8080/recall \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Where does the user live?",
    "session_id": "s1",
    "user_id": "u1",
    "max_tokens": 256
  }'
```

Inspect structured memories:

```bash
curl http://localhost:8080/users/u1/memories
```

Search:

```bash
curl -X POST http://localhost:8080/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Berlin", "session_id": null, "user_id": "u1", "limit": 10}'
```

Delete a session:

```bash
curl -X DELETE http://localhost:8080/sessions/s1
```

## Environment

```text
MEMORY_AUTH_TOKEN optional
NVIDIA_API_KEY optional
NVIDIA_BASE_URL default: https://integrate.api.nvidia.com/v1
NVIDIA_MODEL default: moonshotai/kimi-k2.5
DATABASE_PATH default: /data/memory.db
USE_LLM_EXTRACTION default: true
```

Copy `.env.example` to `.env` for local Docker runs and put your own key there. The repository intentionally does not store real secrets.

## Manual Persistence Check

```bash
cd memory-service
docker compose up --build
# In another terminal, create a turn with curl.
docker compose down
docker compose up
# Recall or inspect /users/u1/memories again.
```

Because `memory_data:/data` is a named volume, the memory database remains available after the service starts again. To remove the data intentionally, run `docker compose down -v`.
