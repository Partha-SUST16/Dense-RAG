import re

from config import settings
from generate import ollama_client
from ingest.chunk import Chunk

_PROMPT = """Context:
{context}

Answer:
{answer}

Is every claim in the Answer supported by the Context? \
Respond with one number from 0.0 to 1.0 only, where 1.0 means fully supported."""


def faithfulness(answer: str, chunks: list[Chunk]) -> float:
    context = "\n".join(f"- {c.metadata['title']}: {c.text}" for c in chunks)
    prompt = _PROMPT.format(context=context, answer=answer)
    response = ollama_client.generate(prompt, model=settings.ollama_judge_model)
    match = re.search(r"[01](?:\.\d+)?", response)
    if not match:
        return 0.0
    return max(0.0, min(1.0, float(match.group())))
