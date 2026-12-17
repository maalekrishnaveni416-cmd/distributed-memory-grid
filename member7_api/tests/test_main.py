
from fastapi.testclient import TestClient
from member7_api.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_generate():
    response = client.post(
        "/generate",
        json={"prompt": "Explain machine learning"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["prompt"] == "Explain machine learning"
    assert data["status"] == "mock"
    assert "generated_text" in data


def test_empty_prompt():
    response = client.post(
        "/generate",
        json={"prompt": ""}
    )
    assert response.status_code == 422


def test_missing_prompt():
    response = client.post(
        "/generate",
        json={}
    )
    assert response.status_code == 422

def test_websocket_stream():
    with client.websocket_connect("/ws/generate") as ws:
        ws.send_text("Explain machine learning")

        chunks = []

        while True:
            event = ws.receive_json()

            if event["type"] == "token":
                chunks.append(event["text"])

            elif event["type"] == "done":
                assert event["status"] == "mock"
                break

        full_response = "".join(chunks).strip()

        assert full_response == (
            "Mock response: LLM integration pending."
        )
