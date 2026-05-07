from dataclasses import dataclass

from ingest.chunk import Chunk, make_chunk_id
from ingest.loader import load_hotpotqa


@dataclass(frozen=True, slots=True)
class TestCase:
    question: str
    gold_answer: str
    gold_chunk_ids: frozenset[str]


def load_testcases(n: int, seed: int) -> tuple[list[Chunk], list[TestCase]]:
    chunks, examples = load_hotpotqa(n, seed)
    testcases = [
        TestCase(
            question=ex.question,
            gold_answer=ex.answer,
            gold_chunk_ids=frozenset(make_chunk_id(t) for t in ex.gold_titles),
        )
        for ex in examples
    ]
    return chunks, testcases
