from __future__ import annotations

from fastapi import Header, HTTPException, status

from .utils import Settings


def make_auth_dependency(settings: Settings):
    async def require_auth(authorization: str | None = Header(default=None)) -> None:
        if not settings.memory_auth_token:
            return
        expected = f"Bearer {settings.memory_auth_token}"
        if authorization != expected:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing bearer token",
            )

    return require_auth
