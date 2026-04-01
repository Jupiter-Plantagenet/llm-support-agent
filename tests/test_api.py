"""API endpoint tests."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app, vsm


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data


@patch("app.main.agent")
def test_chat_endpoint(mock_agent, client):
    mock_agent.answer.return_value = {
        "answer": "Transaction fees are 2.9% + $0.30.",
        "sources": ["Standard fees are 2.9%"],
    }
    with patch.object(type(vsm), "is_ready", new_callable=lambda: property(lambda self: True)):
        response = client.post("/chat", json={"query": "What are the fees?"})

    assert response.status_code == 200
    data = response.json()
    assert "2.9%" in data["answer"]
    assert len(data["sources"]) >= 1


def test_chat_empty_query(client):
    response = client.post("/chat", json={"query": ""})
    assert response.status_code == 422


@patch("app.main.vsm")
def test_ingest_endpoint(mock_vsm_obj, client):
    mock_vsm_obj.add_texts.return_value = 3
    response = client.post(
        "/ingest",
        json={"content": "New FAQ content about billing and refunds."},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["chunks_added"] == 3
