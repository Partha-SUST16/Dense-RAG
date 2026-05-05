from ingest.chunk import Chunk
from retrieval.base import Retriever


class HybridRetriever:
    def __init__(self, bm25: Retriever, dense: Retriever, k: int = 60) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.k = k

    def index(self, chunks: list[Chunk]) -> None:
        self.bm25.index(chunks)
        self.dense.index(chunks)

    def retrieve(self, query: str, top_k: int) -> list[Chunk]:
        candidates = max(top_k, 20)
        bm25_hits = self.bm25.retrieve(query, candidates)
        dense_hits = self.dense.retrieve(query, candidates)

        scores: dict[str, float] = {}
        chunks_by_id: dict[str, Chunk] = {}
        for hits in (bm25_hits, dense_hits):
            for rank, chunk in enumerate(hits):
                scores[chunk.id] = scores.get(chunk.id, 0.0) + 1 / (self.k + rank + 1)
                chunks_by_id[chunk.id] = chunk

        ranked_ids = sorted(scores, key=scores.get, reverse=True)
        return [chunks_by_id[cid] for cid in ranked_ids[:top_k]]
