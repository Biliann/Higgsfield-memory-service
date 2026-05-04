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


def test_health_turn_recall_and_user_memories_contract(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        health = client.get("/health")
        assert health.status_code == 200

        turn = client.post(
            "/turns",
            json={
                "session_id": "contract-session",
                "user_id": "contract-user",
                "messages": [{"role": "user", "content": "I live in Berlin."}],
                "timestamp": "2025-03-15T12:00:00Z",
                "metadata": {"source": "test"},
            },
        )
        assert turn.status_code == 201
        assert isinstance(turn.json()["id"], str)

        recall = client.post(
            "/recall",
            json={
                "query": "Where does the user live?",
                "session_id": "contract-session",
                "user_id": "contract-user",
                "max_tokens": 256,
            },
        )
        assert recall.status_code == 200
        body = recall.json()
        assert "context" in body
        assert "citations" in body
        assert "Berlin" in body["context"]

        memories = client.get("/users/contract-user/memories")
        assert memories.status_code == 200
        first = memories.json()["memories"][0]
        assert first["type"] == "fact"
        assert first["key"] == "current_location"
        assert first["value"] == "Berlin"
        assert first["active"] is True


def test_auth_is_optional_but_enforced_when_configured(tmp_path: Path) -> None:
    settings = Settings(
        memory_auth_token="secret",
        nvidia_api_key=None,
        nvidia_base_url="https://integrate.api.nvidia.com/v1",
        nvidia_model="moonshotai/kimi-k2.5",
        database_path=str(tmp_path / "memory.db"),
        use_llm_extraction=False,
    )
    with TestClient(create_app(settings)) as client:
        assert client.post(
            "/recall",
            json={"query": "anything", "session_id": "s", "user_id": None, "max_tokens": 128},
        ).status_code == 401
        assert client.post(
            "/recall",
            headers={"Authorization": "Bearer secret"},
            json={"query": "anything", "session_id": "s", "user_id": None, "max_tokens": 128},
        ).status_code == 200
