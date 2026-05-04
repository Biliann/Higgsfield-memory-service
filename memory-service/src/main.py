from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Response, status

from .auth import make_auth_dependency
from .db import Database
from .extractor import HybridExtractor
from .memory_logic import save_turn_and_memories
from .models import (
    RecallRequest,
    RecallResponse,
    SearchRequest,
    SearchResponse,
    TurnRequest,
    TurnResponse,
    UserMemoriesResponse,
)
from .recall import build_recall, build_search_response
from .utils import Settings


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    database = Database(settings.database_path)
    extractor = HybridExtractor(settings)
    require_auth = make_auth_dependency(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        database.init_db()
        yield

    app = FastAPI(title="Higgsfield Memory Service", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.db = database
    app.state.extractor = extractor

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/turns", response_model=TurnResponse, status_code=status.HTTP_201_CREATED, dependencies=[Depends(require_auth)])
    def create_turn(turn: TurnRequest) -> TurnResponse:
        turn_id = save_turn_and_memories(database, extractor, turn)
        return TurnResponse(id=turn_id)

    @app.post("/recall", response_model=RecallResponse, dependencies=[Depends(require_auth)])
    def recall(request: RecallRequest) -> RecallResponse:
        return build_recall(database, request)

    @app.post("/search", response_model=SearchResponse, dependencies=[Depends(require_auth)])
    def search(request: SearchRequest) -> SearchResponse:
        return build_search_response(
            database,
            query=request.query,
            user_id=request.user_id,
            session_id=request.session_id,
            limit=request.limit,
        )

    @app.get("/users/{user_id}/memories", response_model=UserMemoriesResponse, dependencies=[Depends(require_auth)])
    def user_memories(user_id: str) -> UserMemoriesResponse:
        return UserMemoriesResponse(memories=database.get_user_memories(user_id))

    @app.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require_auth)])
    def delete_session(session_id: str) -> Response:
        database.delete_session(session_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=[Depends(require_auth)])
    def delete_user(user_id: str) -> Response:
        database.delete_user(user_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return app


app = create_app()
