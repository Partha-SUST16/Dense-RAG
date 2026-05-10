import re
from pathlib import Path

from pypdf import PdfReader

from ingest.chunk import Chunk, make_chunk_id

# Inline heading: a short Title-Case phrase immediately followed by a period,
# e.g. "Paid Time Off. New employees accrue ...".
_INLINE_HEADING = re.compile(
    r"^([A-Z][A-Za-z]+(?:\s+(?:and|of|the|for|[A-Z][A-Za-z]+)){0,4})\.\s+(.+)$"
)


def _split(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    return [" ".join(words[i : i + size]) for i in range(0, len(words), step)]


def _is_standalone_heading(line: str) -> bool:
    words = line.split()
    if not 1 <= len(words) <= 6 or line[-1] in ".?!":
        return False
    caps = sum(1 for w in words if w[:1].isupper())
    return caps >= len(words) - 1


def _segment_page(text: str) -> list[tuple[str | None, str]]:
    """Split a page into (section_heading | None, body) segments using heading cues."""
    segments: list[tuple[str | None, str]] = []
    section: str | None = None
    body: list[str] = []

    def flush() -> None:
        if body:
            segments.append((section, " ".join(body).strip()))

    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        inline = _INLINE_HEADING.match(line)
        if inline:
            flush()
            section, body = inline.group(1), [inline.group(2)]
        elif _is_standalone_heading(line):
            flush()
            section, body = line, []
        else:
            body.append(line)
    flush()
    return segments


def _citation(source: str, page: int, section: str | None, paragraph: int) -> str:
    loc = f"p{page}"
    loc += f' · "{section}"' if section else f" · ¶{paragraph}"
    return f"{source} · {loc}"


def load_pdf(path: str, chunk_words: int = 150, overlap: int = 30) -> list[Chunk]:
    """Extract text from a PDF (or directory of PDFs) into section/paragraph chunks.

    Each page is segmented at heading cues, so chunks carry a section name when one is
    detected and a paragraph index otherwise. The citation is stored in the title so it
    survives retrievers that only persist the title (e.g. the pgvector dense store).
    Scanned/image PDFs yield no text and are skipped.
    """
    p = Path(path)
    pdfs = sorted(p.glob("*.pdf")) if p.is_dir() else [p]

    chunks: list[Chunk] = []
    for pdf in pdfs:
        for page_no, page in enumerate(PdfReader(str(pdf)).pages, 1):
            text = (page.extract_text() or "").strip()
            for para_no, (section, body) in enumerate(_segment_page(text), 1):
                for i, piece in enumerate(_split(body, chunk_words, overlap)):
                    chunks.append(
                        Chunk(
                            id=make_chunk_id(f"{pdf.name}:{page_no}:{para_no}:{i}"),
                            text=piece,
                            metadata={
                                "title": _citation(pdf.name, page_no, section, para_no),
                                "source": pdf.name,
                                "page": page_no,
                                "paragraph": para_no,
                                "section": section,
                            },
                        )
                    )
    return chunks
