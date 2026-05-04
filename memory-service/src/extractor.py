from __future__ import annotations

import json
import logging
import re
from typing import Iterable

from pydantic import ValidationError

from .models import ExtractionResult, MemoryCandidate, TurnMessage, TurnRequest
from .utils import Settings, normalize_text, safe_json_loads, slugify_key, strip_markdown_json


LOGGER = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a memory extraction engine for an AI agent. Extract durable, useful, structured memories from a conversation turn. Return only valid JSON.

Schema:
{
  "memories": [
    {
      "type": "fact | preference | opinion | event",
      "key": "snake_case_key",
      "value": "clear standalone value",
      "confidence": 0.0-1.0,
      "scope": "user | session",
      "mutable": true,
      "reason": "short reason"
    }
  ]
}

Rules:
- Extract structured knowledge, not raw message chunks.
- Prefer facts about the user.
- Extract personal facts, preferences, opinions, events, corrections, and implicit facts.
- Extract implicit facts only when reasonably clear.
- Do not invent facts.
- If nothing useful exists, return {"memories":[]}.
- For corrections like "actually, not X, Y", extract the corrected fact.
- Use stable keys like current_location, previous_location, employment, job_title, pet, preferred_answer_style, favorite_language, current_project, upcoming_event.
"""


class HybridExtractor:
    def __init__(self, settings: Settings):
        self.settings = settings

    def extract(self, turn: TurnRequest) -> list[MemoryCandidate]:
        if self.settings.use_llm_extraction and self.settings.nvidia_api_key:
            try:
                memories = self._extract_with_llm(turn)
                if memories is not None:
                    return memories
            except Exception:
                LOGGER.exception("LLM extraction failed; falling back to rules")
        return self._extract_with_rules(turn)

    def _extract_with_llm(self, turn: TurnRequest) -> list[MemoryCandidate] | None:
        try:
            from openai import OpenAI
        except ImportError:
            LOGGER.warning("OpenAI SDK is not installed; using rule-based extraction")
            return None

        client = OpenAI(api_key=self.settings.nvidia_api_key, base_url=self.settings.nvidia_base_url)
        conversation = "\n".join(format_message(message) for message in turn.messages)
        user_prompt = (
            "Extract memories from this conversation turn.\n\n"
            f"session_id: {turn.session_id}\n"
            f"user_id: {turn.user_id or 'null'}\n"
            f"timestamp: {turn.timestamp.isoformat()}\n\n"
            f"{conversation}"
        )
        response = client.chat.completions.create(
            model=self.settings.nvidia_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=1000,
        )
        content = response.choices[0].message.content or ""
        try:
            return self._parse_llm_json(content)
        except (json.JSONDecodeError, ValidationError):
            LOGGER.warning("LLM returned invalid extraction JSON; retrying repair once")
            repair_response = client.chat.completions.create(
                model=self.settings.nvidia_model,
                messages=[
                    {"role": "system", "content": "Return only valid JSON matching the requested schema."},
                    {"role": "user", "content": f"Repair this into valid extraction JSON:\n{content}"},
                ],
                temperature=0,
                max_tokens=1000,
            )
            repaired = repair_response.choices[0].message.content or ""
            return self._parse_llm_json(repaired)

    @staticmethod
    def _parse_llm_json(content: str) -> list[MemoryCandidate]:
        parsed = safe_json_loads(strip_markdown_json(content), default=None)
        if parsed is None:
            raise json.JSONDecodeError("Invalid JSON", content, 0)
        return ExtractionResult.model_validate(parsed).memories

    def _extract_with_rules(self, turn: TurnRequest) -> list[MemoryCandidate]:
        text = "\n".join(message.content for message in turn.messages if message.role == "user")
        text = normalize_text(text)
        if not text:
            return []

        memories: list[MemoryCandidate] = []
        memories.extend(_location_memories(text))
        memories.extend(_employment_memories(text))
        memories.extend(_pet_memories(text))
        memories.extend(_preference_memories(text))
        memories.extend(_opinion_memories(text))
        memories.extend(_event_memories(text))
        memories.extend(_correction_memories(text))
        return _dedupe(memories)


def format_message(message: TurnMessage) -> str:
    if message.role == "tool":
        name = f" name={message.name}" if message.name else ""
        return f"tool{name}: {message.content}"
    return f"{message.role}: {message.content}"


def _location_memories(text: str) -> Iterable[MemoryCandidate]:
    moved = re.finditer(
        r"\bI\s+(?:just\s+|recently\s+)?moved\s+to\s+(?P<to>[^.,;!\n]+?)\s+from\s+(?P<from>[^.,;!\n]+)",
        text,
        re.IGNORECASE,
    )
    for match in moved:
        to_location = _clean_entity(match.group("to"))
        from_location = _clean_entity(match.group("from"))
        if to_location:
            yield MemoryCandidate(
                type="fact",
                key="current_location",
                value=to_location,
                confidence=0.95,
                mutable=True,
                reason="User described a move to a new current location.",
            )
        if from_location:
            yield MemoryCandidate(
                type="fact",
                key="previous_location",
                value=from_location,
                confidence=0.9,
                mutable=False,
                reason="User described the place they moved from.",
            )

    for match in re.finditer(
        r"\bI\s+(?:currently\s+)?live\s+in\s+(?P<location>[^.,;!\n]+)",
        text,
        re.IGNORECASE,
    ):
        location = _clean_entity(match.group("location"))
        if location:
            yield MemoryCandidate(
                type="fact",
                key="current_location",
                value=location,
                confidence=0.92,
                mutable=True,
                reason="User stated where they live.",
            )


def _employment_memories(text: str) -> Iterable[MemoryCandidate]:
    patterns = [
        (r"\bI\s+(?:currently\s+)?work\s+(?:at|for)\s+(?P<company>[^.,;!\n]+)", "User stated current employer."),
        (r"\bI\s+(?:just\s+)?joined\s+(?P<company>[^.,;!\n]+)", "User stated a new employer."),
        (r"\bI\s+(?:just\s+)?started\s+at\s+(?P<company>[^.,;!\n]+)", "User stated a new employer."),
    ]
    for pattern, reason in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            company = _clean_entity(match.group("company"))
            if company:
                yield MemoryCandidate(
                    type="fact",
                    key="employment",
                    value=company,
                    confidence=0.9,
                    mutable=True,
                    reason=reason,
                )

    for match in re.finditer(r"\bI\s+am\s+(?:a|an)\s+(?P<title>[^.,;!\n]+)", text, re.IGNORECASE):
        title = _clean_entity(match.group("title"))
        if title and len(title.split()) <= 5:
            yield MemoryCandidate(
                type="fact",
                key="job_title",
                value=title,
                confidence=0.75,
                mutable=True,
                reason="User stated a role or job title.",
            )


def _pet_memories(text: str) -> Iterable[MemoryCandidate]:
    for match in re.finditer(
        r"\bMy\s+(?P<animal>dog|cat|pet)\s+(?:is\s+)?(?:named|called)\s+(?P<name>[^.,;!\n]+)",
        text,
        re.IGNORECASE,
    ):
        animal = match.group("animal").lower()
        name = _clean_entity(match.group("name"))
        if name:
            yield MemoryCandidate(
                type="fact",
                key="pet",
                value=f"{animal} named {name}",
                confidence=0.95,
                mutable=False,
                reason="User shared a pet name.",
            )


def _preference_memories(text: str) -> Iterable[MemoryCandidate]:
    for match in re.finditer(
        r"\bI\s+(?:really\s+)?prefer\s+(?P<language>Python|TypeScript|JavaScript|Go|Rust|Ruby|Java|C\+\+|C#)\s+for\s+(?:small\s+)?scripts?",
        text,
        re.IGNORECASE,
    ):
        yield MemoryCandidate(
            type="preference",
            key="preferred_script_language",
            value=_canonical_language(match.group("language")),
            confidence=0.92,
            mutable=True,
            reason="User stated a preferred scripting language.",
        )

    for match in re.finditer(
        r"\bI\s+(?:really\s+)?like\s+(?P<language>Python|TypeScript|JavaScript|Go|Rust|Ruby|Java|C\+\+|C#)\s+for\s+(?:small\s+)?scripts?",
        text,
        re.IGNORECASE,
    ):
        yield MemoryCandidate(
            type="preference",
            key="preferred_script_language",
            value=_canonical_language(match.group("language")),
            confidence=0.78,
            mutable=True,
            reason="User expressed a scripting language preference.",
        )

    for match in re.finditer(
        r"\bI\s+prefer\s+(?P<style>(?:concise|direct|brief|short|detailed|step-by-step|verbose)[^.,;!\n]*)",
        text,
        re.IGNORECASE,
    ):
        style = _clean_entity(match.group("style")).lower()
        if style:
            yield MemoryCandidate(
                type="preference",
                key="preferred_answer_style",
                value=style,
                confidence=0.9,
                mutable=True,
                reason="User stated an answer style preference.",
            )

    for match in re.finditer(r"\bMy\s+favorite\s+language\s+is\s+(?P<language>[^.,;!\n]+)", text, re.IGNORECASE):
        language = _clean_entity(match.group("language"))
        if language:
            yield MemoryCandidate(
                type="preference",
                key="favorite_language",
                value=language,
                confidence=0.9,
                mutable=True,
                reason="User stated a favorite language.",
            )


def _opinion_memories(text: str) -> Iterable[MemoryCandidate]:
    for match in re.finditer(r"\bI\s+hate\s+(?P<thing>[^.,;!\n]+)", text, re.IGNORECASE):
        thing = _clean_entity(match.group("thing"))
        if thing:
            yield MemoryCandidate(
                type="opinion",
                key=f"opinion_{slugify_key(thing)[:40]}",
                value=f"dislikes {thing}",
                confidence=0.85,
                mutable=True,
                reason="User expressed a negative opinion.",
            )

    for match in re.finditer(r"\bI\s+like\s+(?P<thing>[^.,;!\n]+)", text, re.IGNORECASE):
        thing = _clean_entity(match.group("thing"))
        if thing and " for script" not in thing.lower():
            yield MemoryCandidate(
                type="opinion",
                key=f"opinion_{slugify_key(thing)[:40]}",
                value=f"likes {thing}",
                confidence=0.78,
                mutable=True,
                reason="User expressed a positive opinion.",
            )


def _event_memories(text: str) -> Iterable[MemoryCandidate]:
    for match in re.finditer(r"\bI\s+am\s+preparing\s+for\s+(?P<event>[^.,;!\n]+)", text, re.IGNORECASE):
        event = _clean_entity(match.group("event"))
        if event:
            yield MemoryCandidate(
                type="event",
                key="upcoming_event",
                value=event,
                confidence=0.82,
                mutable=True,
                reason="User mentioned a preparation target.",
            )

    for match in re.finditer(r"\bI\s+have\s+an\s+interview\s+at\s+(?P<company>[^.,;!\n]+)", text, re.IGNORECASE):
        company = _clean_entity(match.group("company"))
        if company:
            yield MemoryCandidate(
                type="event",
                key="upcoming_event",
                value=f"interview at {company}",
                confidence=0.9,
                mutable=True,
                reason="User mentioned an upcoming interview.",
            )


def _correction_memories(text: str) -> Iterable[MemoryCandidate]:
    for match in re.finditer(r"\bActually,\s+I\s+meant\s+(?P<value>[^.,;!\n]+)", text, re.IGNORECASE):
        value = _clean_entity(match.group("value"))
        if value:
            yield MemoryCandidate(
                type="fact",
                key="correction",
                value=value,
                confidence=0.55,
                scope="session",
                mutable=True,
                reason="User made an ambiguous correction.",
            )

    for match in re.finditer(r"\bnot\s+(?P<old>[^,.;!\n]+),\s+(?P<new>[^.,;!\n]+)", text, re.IGNORECASE):
        value = _clean_entity(match.group("new"))
        if value:
            yield MemoryCandidate(
                type="fact",
                key="correction",
                value=value,
                confidence=0.55,
                scope="session",
                mutable=True,
                reason="User corrected a prior statement without a clear key.",
            )


def _clean_entity(value: str) -> str:
    cleaned = normalize_text(value)
    cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+(?:now|currently)$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip(" .,!?:;\"'")


def _canonical_language(value: str) -> str:
    mapping = {
        "python": "Python",
        "typescript": "TypeScript",
        "javascript": "JavaScript",
        "go": "Go",
        "rust": "Rust",
        "ruby": "Ruby",
        "java": "Java",
        "c++": "C++",
        "c#": "C#",
    }
    return mapping.get(value.strip().lower(), value.strip())


def _dedupe(memories: Iterable[MemoryCandidate]) -> list[MemoryCandidate]:
    seen: set[tuple[str, str, str]] = set()
    result: list[MemoryCandidate] = []
    for memory in memories:
        key = (memory.type, memory.key, memory.value.casefold())
        if key in seen:
            continue
        seen.add(key)
        result.append(memory)
    return result
