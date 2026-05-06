from generate import ollama_client
from ingest.chunk import Chunk

_TEMPLATE = """Answer the question concisely using only the context below. \
If the context does not contain the answer, say you don't know.

Context:
{context}

Question: {question}
Answer:"""


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n".join(
        f"[{i}] {c.metadata['title']}: {c.text}" for i, c in enumerate(chunks, 1)
    )
    return _TEMPLATE.format(context=context, question=question)


def answer(question: str, chunks: list[Chunk]) -> str:
    return ollama_client.generate(build_prompt(question, chunks)).strip()
