"""HTTP API serving the text-generation model, so many clients can send requests."""

import logging
import os
import threading
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .main import MAX_NEW_TOKENS, build_pipeline, generate

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

API_HOST = os.environ.get("API_HOST", "0.0.0.0")
API_PORT = int(os.environ.get("API_PORT", "8000"))


class InputText(BaseModel):
    text: str = Field(min_length=1)
    max_new_tokens: int = Field(default=MAX_NEW_TOKENS, ge=1, le=2048)


class OutputText(BaseModel):
    text: str


# One model instance shared by all requests. Generation runs one at a time: the
# model is not safe to call from several threads at once, and on a single GPU
# parallel calls would not be faster anyway.
_state: dict = {}
_generate_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup, not on import or per request."""
    logger.info("Loading model...")
    _state["pipeline"] = build_pipeline()
    logger.info("Model loaded")
    yield
    _state.clear()


app = FastAPI(title="gen-ai-kubernetes", lifespan=lifespan)


@app.get("/health")
async def health():
    """Liveness/readiness probe for Kubernetes; ready once the model is loaded."""
    if "pipeline" not in _state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy"}


@app.post("/generate", response_model=OutputText)
def generate_text(prompt: InputText):
    """Generate a reply. A plain `def`: FastAPI runs it in a worker thread, so the
    blocking model call does not freeze the server (e.g. /health stays responsive)."""
    try:
        with _generate_lock:
            reply = generate(_state["pipeline"], prompt.text, prompt.max_new_tokens)
    except Exception as e:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")
    return OutputText(text=reply)


def main() -> None:
    """Entry point for running the API server."""
    uvicorn.run("gen_ai_kubernetes.server:app", host=API_HOST, port=API_PORT)


if __name__ == "__main__":
    main()
