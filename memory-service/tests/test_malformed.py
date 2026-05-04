from pathlib import Path

from fastapi.testclient import TestClient

from src.main import create_app
from src.utils import Settings


def _client(tmp_path: Path) -> TestClient:
    settings = Settings(
        memory_auth_token=None,
        nvidia_api_key=None,
        nvidia_base_url="https://integrate.api.nvidia.com/v1",
        nvidia_model="moonshotai/kimi-k2.5",
        database_path=str(tmp_path / "memory.db"),
        use_llm_extraction=False,
    )
    return TestClient(create_app(settings))


def test_missing_session_id_returns_422(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        response = client.post(
            "/turns",
            json={
                "user_id": "u1",
                "messages": [{"role": "user", "content": "I live in Berlin."}],
                "timestamp": "2025-01-01T00:00:00Z",
                "metadata": {},
            },
        )
        assert response.status_code == 422


def test_bad_role_returns_422(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        response = client.post(
            "/turns",
            json={
                "session_id": "s1",
                "user_id": "u1",
                "messages": [{"role": "alien", "content": "hello"}],
                "timestamp": "2025-01-01T00:00:00Z",
                "metadata": {},
            },
        )
        assert response.status_code == 422


def test_empty_query_returns_422(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        response = client.post(
            "/recall",
            json={"query": "", "session_id": "s1", "user_id": "u1", "max_tokens": 128},
        )
        assert response.status_code == 422


def test_unicode_and_tool_messages_do_not_crash(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        response = client.post(
            "/turns",
            json={
                "session_id": "unicode-session",
                "user_id": "unicode-user",
                "messages": [
                    {"role": "tool", "name": "geo", "content": "{\"ok\": true}"},
                    {"role": "user", "content": "I live in Reykjavík ☃."},
                ],
                "timestamp": "2025-01-01T00:00:00Z",
                "metadata": {"emoji": "☃"},
            },
        )
        assert response.status_code == 201
        recall = client.post(
            "/recall",
            json={
                "query": "Where does the user live?",
                "session_id": "unicode-session",
                "user_id": "unicode-user",
                "max_tokens": 256,
            },
        )
        assert recall.status_code == 200
        assert "Reykjavík" in recall.json()["context"]
