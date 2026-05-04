from pathlib import Path

from fastapi.testclient import TestClient

from src.main import create_app
from src.utils import Settings


def _settings(db_path: Path) -> Settings:
    return Settings(
        memory_auth_token=None,
        nvidia_api_key=None,
        nvidia_base_url="https://integrate.api.nvidia.com/v1",
        nvidia_model="moonshotai/kimi-k2.5",
        database_path=str(db_path),
        use_llm_extraction=False,
    )


def test_sqlite_file_persists_across_app_instances(tmp_path: Path) -> None:
    db_path = tmp_path / "persistent-memory.db"

    with TestClient(create_app(_settings(db_path))) as client:
        response = client.post(
            "/turns",
            json={
                "session_id": "persist-session",
                "user_id": "persist-user",
                "messages": [{"role": "user", "content": "My dog is named Biscuit."}],
                "timestamp": "2025-01-01T00:00:00Z",
                "metadata": {},
            },
        )
        assert response.status_code == 201

    with TestClient(create_app(_settings(db_path))) as client:
        memories = client.get("/users/persist-user/memories").json()["memories"]
        assert any(memory["key"] == "pet" and "Biscuit" in memory["value"] for memory in memories)


def test_delete_session_removes_session_data(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path / "memory.db"))) as client:
        client.post(
            "/turns",
            json={
                "session_id": "delete-me",
                "user_id": "delete-user",
                "messages": [{"role": "user", "content": "I live in Berlin."}],
                "timestamp": "2025-01-01T00:00:00Z",
                "metadata": {},
            },
        )
        response = client.delete("/sessions/delete-me")
        assert response.status_code == 204
        recall = client.post(
            "/recall",
            json={"query": "Where does the user live?", "session_id": "delete-me", "user_id": "delete-user", "max_tokens": 256},
        ).json()
        assert recall["context"] == ""
        assert recall["citations"] == []
