from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .utils import normalize_text, slugify_key


MemoryType = Literal["fact", "preference", "opinion", "event"]
MessageRole = Literal["user", "assistant", "tool"]


class TurnMessage(BaseModel):
    role: MessageRole
    content: str = Field(min_length=0)
    name: str | None = None


class TurnRequest(BaseModel):
    session_id: str = Field(min_length=1)
    user_id: str | None = None
    messages: list[TurnMessage] = Field(default_factory=list)
    timestamp: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class TurnResponse(BaseModel):
    id: str


class RecallRequest(BaseModel):
    query: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    user_id: str | None = None
    max_tokens: int = Field(default=1024, ge=64, le=8192)


class Citation(BaseModel):
    turn_id: str
    score: float
    snippet: str


class RecallResponse(BaseModel):
    context: str
    citations: list[Citation]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    session_id: str | None = None
    user_id: str | None = None
    limit: int = Field(default=10, ge=1, le=50)


class SearchResult(BaseModel):
    content: str
    score: float
    session_id: str
    timestamp: str
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    results: list[SearchResult]


class MemoryCandidate(BaseModel):
    type: MemoryType
    key: str = Field(min_length=1)
    value: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    scope: Literal["user", "session"] = "user"
    mutable: bool = True
    reason: str = ""

    @field_validator("key")
    @classmethod
    def normalize_key(cls, value: str) -> str:
        return slugify_key(value)

    @field_validator("value")
    @classmethod
    def clean_value(cls, value: str) -> str:
        return normalize_text(value)


class ExtractionResult(BaseModel):
    memories: list[MemoryCandidate] = Field(default_factory=list)


class MemoryRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    type: MemoryType
    key: str
    value: str
    confidence: float
    source_session: str
    source_turn: str
    created_at: str
    updated_at: str
    supersedes: str | None
    active: bool


class UserMemoriesResponse(BaseModel):
    memories: list[MemoryRecord]
