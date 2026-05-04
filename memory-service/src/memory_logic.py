from __future__ import annotations

import logging
from uuid import uuid4

from .db import Database
from .extractor import HybridExtractor
from .models import MemoryCandidate, TurnRequest
from .utils import ensure_iso, normalize_value, utc_now_iso


LOGGER = logging.getLogger(__name__)

MUTABLE_KEYS = {
    "current_location",
    "employment",
    "job_title",
    "relationship_status",
    "preferred_answer_style",
    "favorite_language",
    "preferred_script_language",
    "current_project",
    "school",
    "city",
    "country",
    "upcoming_event",
    "correction",
}


def save_turn_and_memories(db: Database, extractor: HybridExtractor, turn: TurnRequest) -> str:
    turn_id = str(uuid4())
    timestamp = ensure_iso(turn.timestamp)
    try:
        extracted = extractor.extract(turn)
    except Exception:
        LOGGER.exception("Unexpected extraction failure; saving turn without memories")
        extracted = []

    with db.connect() as conn:
        db.insert_turn(conn, turn_id, turn, timestamp)
        now = utc_now_iso()
        for candidate in extracted:
            _upsert_memory(db, conn, turn_id, turn, candidate, now)
    LOGGER.info(
        "saved turn",
        extra={"turn_id": turn_id, "session_id": turn.session_id, "memory_count": len(extracted)},
    )
    return turn_id


def _upsert_memory(db: Database, conn, turn_id: str, turn: TurnRequest, candidate: MemoryCandidate, now: str) -> None:
    user_id = turn.user_id if candidate.scope == "user" and turn.user_id else None
    existing = db.find_active_memory_for_key(
        conn,
        user_id=user_id,
        session_id=turn.session_id,
        key=candidate.key,
    )

    if existing and normalize_value(existing["value"]) == normalize_value(candidate.value):
        db.touch_memory(conn, existing["id"], candidate.confidence, now)
        return

    supersedes = None
    if existing and _is_mutable(candidate):
        supersedes = existing["id"]
        db.deactivate_memory(conn, existing["id"], now)

    db.insert_memory(
        conn,
        memory_id=str(uuid4()),
        turn_id=turn_id,
        turn=turn,
        candidate=candidate,
        user_id=user_id,
        supersedes=supersedes,
        now=now,
    )


def _is_mutable(candidate: MemoryCandidate) -> bool:
    return candidate.mutable or candidate.key in MUTABLE_KEYS or candidate.key.startswith("opinion_")
