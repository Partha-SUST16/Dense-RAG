from typing import Protocol

from ingest.chunk import Chunk


class Retriever(Protocol):
    def index(self, chunks: list[Chunk]) -> None: ...

    def retrieve(self, query: str, top_k: int) -> list[Chunk]: ...
