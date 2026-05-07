from dataclasses import dataclass
from time import perf_counter

from generate.pipeline import answer
from ingest.chunk import Chunk
from retrieval.base import Retriever
from eval.dataset import TestCase


@dataclass(frozen=True, slots=True)
class Trace:
    question: str
    retrieved_ids: list[str]
    retrieved_chunks: list[Chunk]
    answer: str
    retrieval_ms: float
    generation_ms: float
    total_ms: float


def run_trace(retriever: Retriever, tc: TestCase, top_k: int) -> Trace:
    t0 = perf_counter()
    chunks = retriever.retrieve(tc.question, top_k)
    t1 = perf_counter()
    response = answer(tc.question, chunks)
    t2 = perf_counter()
    return Trace(
        question=tc.question,
        retrieved_ids=[c.id for c in chunks],
        retrieved_chunks=chunks,
        answer=response,
        retrieval_ms=(t1 - t0) * 1000,
        generation_ms=(t2 - t1) * 1000,
        total_ms=(t2 - t0) * 1000,
    )
