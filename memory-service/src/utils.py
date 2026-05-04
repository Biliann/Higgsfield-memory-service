from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


TOKEN_RE = re.compile(r"[\w+#.]+", re.UNICODE)


@dataclass(frozen=True)
class Settings:
    memory_auth_token: str | None
    nvidia_api_key: str | None
    nvidia_base_url: str
    nvidia_model: str
    database_path: str
    use_llm_extraction: bool

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            memory_auth_token=_blank_to_none(os.getenv("MEMORY_AUTH_TOKEN")),
            nvidia_api_key=_blank_to_none(os.getenv("NVIDIA_API_KEY")),
            nvidia_base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            nvidia_model=os.getenv("NVIDIA_MODEL", "moonshotai/kimi-k2.5"),
            database_path=os.getenv("DATABASE_PATH", "/data/memory.db"),
            use_llm_extraction=parse_bool(os.getenv("USE_LLM_EXTRACTION", "true")),
        )


def _blank_to_none(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    return value.strip()


def parse_bool(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ensure_iso(value: datetime | str) -> str:
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def safe_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def safe_json_loads(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


def tokenize(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(text or "") if len(token.strip()) > 1}


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip())


def normalize_value(value: str) -> str:
    return normalize_text(value).casefold()


def slugify_key(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "memory"


def strip_markdown_json(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def approximate_tokens(text: str) -> int:
    return max(1, int(len(text) / 4))


def trim_for_snippet(text: str, limit: int = 180) -> str:
    compact = normalize_text(text)
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def fts_query(query: str) -> str:
    # Quote each token so punctuation in user input cannot become FTS syntax.
    tokens = [token.replace('"', '""') for token in TOKEN_RE.findall(query or "")]
    return " OR ".join(f'"{token}"' for token in tokens[:12])
