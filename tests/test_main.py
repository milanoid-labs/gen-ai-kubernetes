from unittest import mock

import torch

from gen_ai_kubernetes import main as main_module
from gen_ai_kubernetes.main import MODEL_ID, build_pipeline, generate, main


def fake_pipeline(reply: str = "I'm fine, thanks!"):
    """A stand-in for the transformers pipeline, so tests never download a model."""
    return mock.Mock(
        return_value=[
            {
                "generated_text": [
                    {"role": "user", "content": "ignored"},
                    {"role": "assistant", "content": reply},
                ]
            }
        ]
    )


def test_build_pipeline(monkeypatch):
    """build_pipeline passes the model id, dtype and HF token to transformers."""
    monkeypatch.setenv("HF_TOKEN", "test-token")
    mock_transformers = mock.Mock()
    monkeypatch.setattr(main_module, "transformers", mock_transformers)
    mock_factory = mock_transformers.pipeline

    build_pipeline()

    mock_factory.assert_called_once_with(
        "text-generation",
        model=MODEL_ID,
        device_map="auto",
        dtype=torch.bfloat16,
        token="test-token",
    )


def test_build_pipeline_without_token(monkeypatch):
    """Without HF_TOKEN the token is None (works for public models)."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    mock_transformers = mock.Mock()
    monkeypatch.setattr(main_module, "transformers", mock_transformers)
    mock_factory = mock_transformers.pipeline

    build_pipeline("some/other-model")

    _, kwargs = mock_factory.call_args
    assert kwargs["model"] == "some/other-model"
    assert kwargs["token"] is None


def test_generate_returns_last_message_content():
    """generate sends a chat message and returns the assistant reply."""
    pipe = fake_pipeline("Hello there")

    answer = generate(pipe, "Hi", max_new_tokens=10)

    assert answer == "Hello there"
    pipe.assert_called_once_with([{"role": "user", "content": "Hi"}], max_new_tokens=10)


def test_main_prints_answer(monkeypatch, capsys):
    """main builds the pipeline, runs the default prompt and prints the reply."""
    monkeypatch.setattr(main_module, "build_pipeline", lambda: fake_pipeline("OK"))

    main()

    assert capsys.readouterr().out.strip() == "OK"
