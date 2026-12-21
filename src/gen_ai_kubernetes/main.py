import os

import torch
import transformers

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
DEFAULT_PROMPT = "Hey how are you doing today?"
MAX_NEW_TOKENS = 256


def build_pipeline(model_id: str = MODEL_ID):
    """Create a text-generation pipeline for the given Hugging Face model."""
    return transformers.pipeline(
        "text-generation",
        model=model_id,
        device_map="auto",
        dtype=torch.bfloat16,
        token=os.environ.get("HF_TOKEN"),
    )


def generate(pipeline, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    """Send a single user message to the pipeline and return the assistant's reply."""
    messages = [{"role": "user", "content": prompt}]
    result = pipeline(messages, max_new_tokens=max_new_tokens)
    return result[0]["generated_text"][-1]["content"]


def main() -> None:
    """Entry point: run one prompt through the model and print the answer."""
    print("\n" + generate(build_pipeline(), DEFAULT_PROMPT))


if __name__ == "__main__":
    main()
