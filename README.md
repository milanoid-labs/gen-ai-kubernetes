# gen-ai-kubernetes

Examples from the O'Reilly book
[Generative AI on Kubernetes](https://learning.oreilly.com/library/view/generative-ai-on/9781098171919/).

| File | Chapter |
|------|---------|
| `src/gen_ai_kubernetes/main.py` – CLI: one prompt through Llama 3.2 1B | Chapter 1 – Deploying Models |
| `src/gen_ai_kubernetes/server.py` – FastAPI server for many requests | Chapter 1 – Deploying Models |

## Setup

The default model, `meta-llama/Llama-3.2-1B-Instruct`, is gated: request access on its
Hugging Face page first, then log in once (the token is stored in `~/.cache/huggingface/token`):

```bash
uvx hf auth login     # or: export HF_TOKEN=...
uv sync               # install deps (incl. dev group)
```

## Usage

```bash
uv run gen-ai-kubernetes                  # run the example (first run downloads ~2.5 GB)
uv run pytest --cov=gen_ai_kubernetes     # tests (model is mocked, no download)
uv run ruff check . && uv run ruff format .
```

## API server

Loads the model once and serves many requests (`API_HOST`/`API_PORT`, default `0.0.0.0:8000`):

```bash
uv run gen-ai-kubernetes-api
curl localhost:8000/health
curl -X POST localhost:8000/generate -H 'content-type: application/json' \
     -d '{"text": "What is Kubernetes?", "max_new_tokens": 100}'
```

Interactive API docs: http://localhost:8000/docs
