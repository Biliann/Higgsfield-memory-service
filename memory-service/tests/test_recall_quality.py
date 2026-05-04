import json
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


def test_scripted_recall_quality_fixture(tmp_path: Path) -> None:
    fixture = json.loads((Path(__file__).parents[1] / "fixtures" / "recall_fixture.json").read_text())
    hits = 0
    total = 0

    with _client(tmp_path) as client:
        for turn in fixture["turns"]:
            response = client.post("/turns", json=turn)
            assert response.status_code == 201

        for probe in fixture["queries"]:
            recall = client.post(
                "/recall",
                json={
                    "query": probe["query"],
                    "session_id": "session-profile-4",
                    "user_id": "user-123",
                    "max_tokens": 512,
                },
            )
            assert recall.status_code == 200
            context = recall.json()["context"]
            for expected in probe["expected"]:
                total += 1
                if expected.lower() in context.lower():
                    hits += 1

    print(f"recall_expected_string_hits={hits}/{total}")
    assert hits >= total - 1


def test_fact_evolution_keeps_history_but_marks_current_active(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        client.post(
            "/turns",
            json={
                "session_id": "s1",
                "user_id": "u1",
                "messages": [{"role": "user", "content": "I work at Stripe."}],
                "timestamp": "2025-03-01T00:00:00Z",
                "metadata": {},
            },
        )
        client.post(
            "/turns",
            json={
                "session_id": "s2",
                "user_id": "u1",
                "messages": [{"role": "user", "content": "I joined Notion."}],
                "timestamp": "2025-03-02T00:00:00Z",
                "metadata": {},
            },
        )
        memories = client.get("/users/u1/memories").json()["memories"]
        employment = [memory for memory in memories if memory["key"] == "employment"]
        assert len(employment) == 2
        assert any(memory["value"] == "Notion" and memory["active"] for memory in employment)
        assert any(memory["value"] == "Stripe" and not memory["active"] for memory in employment)

        recall = client.post(
            "/recall",
            json={"query": "Where does the user work?", "session_id": "s2", "user_id": "u1", "max_tokens": 256},
        ).json()["context"]
        assert "Notion" in recall
        assert "Stripe" in recall
