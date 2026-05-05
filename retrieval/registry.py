from collections.abc import Callable

from retrieval.base import Retriever
from retrieval.bm25 import BM25Retriever


def _bm25() -> Retriever:
    return BM25Retriever()


def _dense() -> Retriever:
    from retrieval.dense import DenseRetriever

    return DenseRetriever()


def _hybrid() -> Retriever:
    from retrieval.dense import DenseRetriever
    from retrieval.hybrid import HybridRetriever

    return HybridRetriever(BM25Retriever(), DenseRetriever())


RETRIEVERS: dict[str, Callable[[], Retriever]] = {
    "bm25": _bm25,
    "dense": _dense,
    "hybrid": _hybrid,
}
