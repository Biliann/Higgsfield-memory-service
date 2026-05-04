from __future__ import annotations

import math
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any

from .db import Database
from .models import Citation, RecallRequest, RecallResponse, SearchResult, SearchResponse
from .utils import approximate_tokens, safe_json_loads, tokenize, trim_for_snippet


TYPE_PRIORITY = {
    "fact": 1.5,
    "preference": 1.3,
    "event": 1.0,
    "opinion": 0.9,
}

QUERY_KEY_HINTS = {
    "current_location": {"where", "live", "lives", "living", "location", "located", "city", "home"},
    "previous_location": {"from", "previous", "before", "moved", "lived"},
    "employment": {"work", "works", "job", "company", "employer", "employment"},
    "job_title": {"role", "title", "job"},
    "pet": {"pet", "dog", "cat", "name", "named"},
    "preferred_answer_style": {"answer", "respond", "style", "concise", "direct", "brief", "detailed"},
    "preferred_script_language": {"language", "script", "scripts", "python", "typescript", "javascript"},
    "favorite_language": {"language", "favorite", "python", "typescript", "javascript"},
    "upcoming_event": {"interview", "event", "preparing", "prepare"},
}

BROAD_PROFILE_TERMS = {"user", "know", "remember", "profile", "context", "facts"}


def build_recall(db: Database, request: RecallRequest) -> RecallResponse:
    query_tokens = tokenize(request.query)
    active_memories = db.get_active_memories_for_recall(request.user_id, request.session_id)
    fts_hits = db.search_memories_for_recall(request.query, request.user_id, request.session_id)
    fts_ids = {row["id"] for row in fts_hits}
    by_id: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for memory in active_memories:
        by_id[memory["id"]] = memory
    for memory in fts_hits:
        by_id[memory["id"]] = memory

    scored = []
    for memory in by_id.values():
        relevance = _relevance(memory, query_tokens, bool(query_tokens & BROAD_PROFILE_TERMS), memory["id"] in fts_ids)
        if relevance <= 0:
            continue
        scored.append((memory, _score_memory(memory, query_tokens, request.session_id, memory["id"] in fts_ids, relevance)))

    if not scored:
        recent = _relevant_recent_turns(db, request.session_id, query_tokens)
        if not recent:
            return RecallResponse(context="", citations=[])
        return _assemble_context([], recent, request.max_tokens)

    scored.sort(key=lambda item: item[1], reverse=True)
    memories_with_scores = [(memory, score, _history_chain(db, memory)) for memory, score in scored]
    recent_turns = _relevant_recent_turns(db, request.session_id, query_tokens)
    return _assemble_context(memories_with_scores, recent_turns, request.max_tokens)


def build_search_response(db: Database, query: str, user_id: str | None, session_id: str | None, limit: int) -> SearchResponse:
    rows = db.search_memories(query, user_id=user_id, session_id=session_id, limit=limit)
    results: list[SearchResult] = []
    for row in rows:
        rank = abs(float(row.get("rank") or 0.0))
        score = round(1.0 / (1.0 + rank), 4)
        metadata = safe_json_loads(row.get("metadata_json"), {})
        results.append(
            SearchResult(
                content=Database.memory_text(row["type"], row["key"], row["value"]),
                score=score,
                session_id=row["session_id"],
                timestamp=row["timestamp"],
                metadata=metadata,
            )
        )
    return SearchResponse(results=results)


def _score_memory(memory: dict[str, Any], query_tokens: set[str], session_id: str, fts_hit: bool, relevance: float) -> float:
    text_tokens = _memory_tokens(memory)
    overlap = len(query_tokens & text_tokens)
    score = 0.0
    if memory.get("active"):
        score += 2.0
    if overlap:
        score += 2.0
    if fts_hit:
        score += 2.0
    score += TYPE_PRIORITY.get(memory["type"], 0.0)
    score += float(memory.get("confidence") or 0.0)
    score += _recency_bonus(memory.get("updated_at"))
    if memory.get("session_id") == session_id:
        score += 0.5
    score += relevance
    return round(score, 4)


def _relevance(memory: dict[str, Any], query_tokens: set[str], broad_query: bool, fts_hit: bool) -> float:
    if not query_tokens:
        return 0.0
    if fts_hit:
        return 2.0
    overlap = query_tokens & _memory_tokens(memory)
    if overlap:
        return 1.5 + min(len(overlap), 3) * 0.2
    hints = QUERY_KEY_HINTS.get(memory["key"], set())
    if hints and query_tokens & hints:
        return 1.4
    if memory["key"].startswith("opinion_") and {"opinion", "feel", "thinks", "think"} & query_tokens:
        return 1.2
    if broad_query:
        return 0.8
    return 0.0


def _memory_tokens(memory: dict[str, Any]) -> set[str]:
    return tokenize(f"{memory['type']} {memory['key'].replace('_', ' ')} {memory['value']}")


def _recency_bonus(updated_at: str | None) -> float:
    if not updated_at:
        return 0.0
    try:
        dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    days = max(0.0, (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds() / 86400)
    return round(0.5 * math.exp(-days / 30), 4)


def _history_chain(db: Database, memory: dict[str, Any]) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    seen: set[str] = set()
    current = memory.get("supersedes")
    while current and current not in seen and len(history) < 5:
        seen.add(current)
        old = db.get_memory(current)
        if not old:
            break
        history.append(old)
        current = old.get("supersedes")
    return history


def _relevant_recent_turns(db: Database, session_id: str, query_tokens: set[str]) -> list[dict[str, Any]]:
    recent = []
    for turn in db.get_recent_turns(session_id, limit=5):
        text = " ".join(message.get("content", "") for message in turn["messages"] if message.get("role") != "tool")
        if not text.strip():
            continue
        overlap = tokenize(text) & query_tokens
        if overlap:
            turn["snippet"] = trim_for_snippet(text)
            turn["score"] = 0.5 + min(len(overlap), 4) * 0.2
            recent.append(turn)
    return recent


def _assemble_context(
    memories_with_scores: list[tuple[dict[str, Any], float, list[dict[str, Any]]]],
    recent_turns: list[dict[str, Any]],
    max_tokens: int,
) -> RecallResponse:
    budget = int(max_tokens * 1.2)
    sections: list[tuple[str, list[tuple[str, dict[str, Any] | None, float]]]] = [
        ("## Known facts about this user", []),
        ("## Preferences and opinions", []),
        ("## Relevant recent context", []),
    ]
    fact_lines: list[tuple[str, dict[str, Any], float]] = []
    preference_lines: list[tuple[str, dict[str, Any], float]] = []

    for memory, score, history in memories_with_scores:
        line = _format_memory_line(memory, history)
        if memory["type"] in {"preference", "opinion"}:
            preference_lines.append((line, memory, score))
        else:
            fact_lines.append((line, memory, score))

    seen_lines: set[str] = set()
    for line, memory, score in fact_lines:
        if line not in seen_lines:
            sections[0][1].append((line, memory, score))
            seen_lines.add(line)
    for line, memory, score in preference_lines:
        if line not in seen_lines:
            sections[1][1].append((line, memory, score))
            seen_lines.add(line)
    for turn in recent_turns:
        line = f"[{turn['timestamp'][:10]}] {turn['snippet']}"
        sections[2][1].append((line, {"_recent": True, "source_turn": turn["id"]}, float(turn["score"])))

    parts: list[str] = []
    citations_by_turn: dict[str, Citation] = {}
    used_tokens = 0

    for title, lines in sections:
        if not lines:
            continue
        section_lines: list[str] = []
        for line, memory, score in lines:
            candidate = f"- {line}"
            candidate_tokens = approximate_tokens(candidate)
            if used_tokens + candidate_tokens + approximate_tokens(title) > budget:
                break
            section_lines.append(candidate)
            used_tokens += candidate_tokens
            if memory is not None and memory.get("_recent"):
                existing = citations_by_turn.get(memory["source_turn"])
                if existing is None or score > existing.score:
                    citations_by_turn[memory["source_turn"]] = Citation(
                        turn_id=memory["source_turn"],
                        score=round(score, 4),
                        snippet=line,
                    )
            elif memory is not None:
                snippet = trim_for_snippet(Database.memory_text(memory["type"], memory["key"], memory["value"]))
                existing = citations_by_turn.get(memory["source_turn"])
                if existing is None or score > existing.score:
                    citations_by_turn[memory["source_turn"]] = Citation(
                        turn_id=memory["source_turn"],
                        score=round(score, 4),
                        snippet=snippet,
                    )
        if section_lines:
            parts.append(title + "\n" + "\n".join(section_lines))
            used_tokens += approximate_tokens(title)

    return RecallResponse(context="\n\n".join(parts), citations=list(citations_by_turn.values()))


def _format_memory_line(memory: dict[str, Any], history: list[dict[str, Any]]) -> str:
    key = memory["key"]
    value = memory["value"]
    previous_values = [old["value"] for old in history if old.get("value") and old.get("value") != value]

    if key == "current_location":
        if previous_values:
            return f"Current location: {value}. Previously lived in {previous_values[0]}."
        return f"Current location: {value}."
    if key == "previous_location":
        return f"Previous location: {value}."
    if key == "employment":
        if previous_values:
            return f"Employment: currently works at {value}. Previously worked at {previous_values[0]}."
        return f"Employment: currently works at {value}."
    if key == "preferred_answer_style":
        return f"Prefers {value}."
    if key == "preferred_script_language":
        if previous_values:
            return f"Preferred script language: {value}. Previously preferred {previous_values[0]}."
        return f"Preferred script language: {value}."
    if key == "pet":
        return f"Pet: {value}."
    if key == "upcoming_event":
        return f"Upcoming event: {value}."
    if key.startswith("opinion_"):
        return f"{_label(key)}: {value}."
    return f"{_label(key)}: {value}."


def _label(key: str) -> str:
    return key.replace("_", " ").strip().capitalize()
