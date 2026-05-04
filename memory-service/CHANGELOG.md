# Changelog

## v6 Budget-Aware Context Assembly And Tests

- What changed: Added token-aware context assembly, citations, fixture-based recall tests, malformed-input tests, session isolation tests, and persistence tests.
- Why: The challenge asks for recall that is useful to an agent, bounded by `max_tokens`, and protected against common regressions.
- Result: Recall returns compact sections and the test suite checks the contract plus the highest-risk memory behaviors.
- Next step: Add latency benchmarks once realistic LLM extraction traffic is available.

## v5 Hybrid Recall + FTS

- What changed: Added SQLite FTS5 indexing and a transparent scoring function combining active memories, FTS hits, keyword overlap, confidence, recency, and same-session bonus.
- Why: Pure top-k search is hard to inspect and can miss stable user facts that should be prioritized.
- Result: Queries such as location, employment, pet, answer style, and scripting-language preference resolve to structured context with citations.
- Next step: Add optional embedding reranking only if the product needs semantic matching beyond this challenge.

## v4 Supersession For Mutable Facts

- What changed: Added deterministic update logic for mutable keys such as `current_location`, `employment`, and answer preferences.
- Why: Users move, change jobs, and correct themselves; the service must represent current state without losing history.
- Result: Old values are marked inactive, new values stay active, and recall phrases history clearly.
- Next step: Expand contradiction handling for nuanced opinion changes.

## v3 Rule-Based Fallback

- What changed: Implemented deterministic extraction patterns for locations, jobs, pets, preferences, opinions, corrections, and interviews.
- Why: The service must work without `NVIDIA_API_KEY` and must remain testable offline.
- Result: The core challenge flows work with no external API calls.
- Next step: Add more patterns as real agent conversations reveal them.

## v2 Structured Extraction With Kimi

- What changed: Added optional OpenAI-compatible NVIDIA NIM/Kimi extraction with strict JSON validation and one repair retry.
- Why: LLM extraction can capture more flexible phrasing than rules alone.
- Result: When configured, Kimi can extract structured memories while failures safely fall back to rules.
- Next step: Add request timeout tuning and extraction telemetry for production deployment.

## v1 Contract-First FastAPI + SQLite

- What changed: Created the FastAPI service, Pydantic request/response models, SQLite schema, Dockerfile, and Compose configuration.
- Why: The HTTP contract and durable storage are the foundation of the take-home challenge.
- Result: The service exposes the required endpoints and persists turns and memories in `/data/memory.db`.
- Next step: Build richer recall and evolution logic on top of the schema.
