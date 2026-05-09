from pathlib import Path

from pypdf import PdfReader

from ingest.chunk import Chunk, make_chunk_id


def _split(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    return [" ".join(words[i : i + size]) for i in range(0, len(words), step)]


def load_pdf(path: str, chunk_words: int = 150, overlap: int = 30) -> list[Chunk]:
    """Extract text from a PDF file (or directory of PDFs) into per-page word chunks.

    Chunk size stays under the embedding model's token window. Scanned/image PDFs
    yield no text and are skipped.
    """
    p = Path(path)
    pdfs = sorted(p.glob("*.pdf")) if p.is_dir() else [p]

    chunks: list[Chunk] = []
    for pdf in pdfs:
        for page_no, page in enumerate(PdfReader(str(pdf)).pages, 1):
            text = (page.extract_text() or "").strip()
            for i, piece in enumerate(_split(text, chunk_words, overlap)):
                chunks.append(
                    Chunk(
                        id=make_chunk_id(f"{pdf.name}:{page_no}:{i}"),
                        text=piece,
                        metadata={
                            "title": f"{pdf.name} p{page_no}",
                            "source": pdf.name,
                            "page": page_no,
                        },
                    )
                )
    return chunks
