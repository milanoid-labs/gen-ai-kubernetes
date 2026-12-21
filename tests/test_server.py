from unittest import mock

import pytest
from fastapi.testclient import TestClient

from gen_ai_kubernetes import server
from gen_ai_kubernetes.server import app


@pytest.fixture
def fake_pipe():
    """A stand-in for the transformers pipeline, so tests never load a model."""
    return mock.Mock(
        return_value=[
            {
                "generated_text": [
                    {"role": "user", "content": "ignored"},
                    {"role": "assistant", "content": "Hi from the model"},
                ]
            }
        ]
    )


@pytest.fixture
def client(monkeypatch, fake_pipe):
    monkeypatch.setattr(server, "build_pipeline", lambda: fake_pipe)
    with TestClient(app) as client:  # `with` runs the startup (model loading)
        yield client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_health_before_model_loaded():
    """Without `with`, startup does not run, so no model is loaded: not ready."""
    response = TestClient(app).get("/health")
    assert response.status_code == 503


def test_generate(client, fake_pipe):
    response = client.post("/generate", json={"text": "Hello", "max_new_tokens": 5})
    assert response.status_code == 200
    assert response.json() == {"text": "Hi from the model"}
    fake_pipe.assert_called_once_with(
        [{"role": "user", "content": "Hello"}], max_new_tokens=5
    )


def test_generate_default_max_new_tokens(client, fake_pipe):
    client.post("/generate", json={"text": "Hello"})
    _, kwargs = fake_pipe.call_args
    assert kwargs["max_new_tokens"] == server.MAX_NEW_TOKENS


@pytest.mark.parametrize(
    "payload", [{}, {"text": ""}, {"text": "Hi", "max_new_tokens": 0}]
)
def test_generate_invalid_input(client, payload):
    assert client.post("/generate", json=payload).status_code == 422


def test_generate_error(client, fake_pipe):
    fake_pipe.side_effect = RuntimeError("out of memory")
    response = client.post("/generate", json={"text": "Hello"})
    assert response.status_code == 500
    assert "out of memory" in response.json()["detail"]


def test_main_starts_uvicorn(monkeypatch):
    mock_run = mock.Mock()
    monkeypatch.setattr(server.uvicorn, "run", mock_run)

    server.main()

    mock_run.assert_called_once_with(
        "gen_ai_kubernetes.server:app", host="0.0.0.0", port=8000
    )
