import httpx

from config import settings


def generate(prompt: str, model: str | None = None) -> str:
    resp = httpx.post(
        f"{settings.ollama_host}/api/generate",
        json={
            "model": model or settings.ollama_model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0},
        },
        timeout=settings.request_timeout,
    )
    resp.raise_for_status()
    return resp.json()["response"]
