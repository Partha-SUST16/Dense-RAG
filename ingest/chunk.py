import hashlib
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    text: str
    metadata: dict


def make_chunk_id(title: str) -> str:
    return hashlib.sha1(title.encode()).hexdigest()[:16]
