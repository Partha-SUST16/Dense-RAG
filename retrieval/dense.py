import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from config import settings
from ingest.chunk import Chunk

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS chunks (
    id        TEXT PRIMARY KEY,
    title     TEXT NOT NULL,
    text      TEXT NOT NULL,
    embedding vector({dim}) NOT NULL
)
"""


class DenseRetriever:
    def __init__(self) -> None:
        self.model = SentenceTransformer(settings.embed_model)
        self.conn = psycopg.connect(settings.dsn)
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        self.conn.commit()
        register_vector(self.conn)

    def index(self, chunks: list[Chunk]) -> None:
        with self.conn.cursor() as cur:
            cur.execute(_CREATE_TABLE.format(dim=settings.embed_dim))
            embeddings = self.model.encode(
                [c.text for c in chunks], normalize_embeddings=True
            )
            cur.executemany(
                """INSERT INTO chunks (id, title, text, embedding)
                   VALUES (%s, %s, %s, %s)
                   ON CONFLICT (id) DO UPDATE
                     SET text = EXCLUDED.text, embedding = EXCLUDED.embedding""",
                [
                    (c.id, c.metadata["title"], c.text, emb)
                    for c, emb in zip(chunks, embeddings)
                ],
            )
        self.conn.commit()

    def retrieve(self, query: str, top_k: int) -> list[Chunk]:
        emb = self.model.encode(query, normalize_embeddings=True)
        with self.conn.cursor() as cur:
            cur.execute(
                """SELECT id, title, text FROM chunks
                   ORDER BY embedding <=> %s LIMIT %s""",
                (emb, top_k),
            )
            rows = cur.fetchall()
        return [Chunk(id=r[0], text=r[2], metadata={"title": r[1]}) for r in rows]
