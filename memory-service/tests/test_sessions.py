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


def test_no_cross_user_leakage(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        client.post(
            "/turns",
            json={
                "session_id": "a-session",
                "user_id": "user-a",
                "messages": [{"role": "user", "content": "I live in Berlin."}],
                "timestamp": "2025-01-01T00:00:00Z",
                "metadata": {},
            },
        )
        client.post(
            "/turns",
            json={
                "session_id": "b-session",
                "user_id": "user-b",
                "messages": [{"role": "user", "content": "I live in Tokyo."}],
                "timestamp": "2025-01-01T00:00:00Z",
                "metadata": {},
            },
        )

        recall = client.post(
            "/recall",
            json={"query": "Where does the user live?", "session_id": "a-session", "user_id": "user-a", "max_tokens": 256},
        ).json()["context"]
        assert "Berlin" in recall
        assert "Tokyo" not in recall


def test_same_user_recalls_across_sessions(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        client.post(
            "/turns",
            json={
                "session_id": "first-session",
                "user_id": "same-user",
                "messages": [{"role": "user", "content": "I live in Berlin."}],
                "timestamp": "2025-01-01T00:00:00Z",
                "metadata": {},
            },
        )
        recall = client.post(
            "/recall",
            json={
                "query": "Where does the user live?",
                "session_id": "second-session",
                "user_id": "same-user",
                "max_tokens": 256,
            },
        ).json()["context"]
        assert "Berlin" in recall
