import argparse

from generate.pipeline import answer
from ingest.pdf import load_pdf
from retrieval.registry import RETRIEVERS


def main() -> None:
    parser = argparse.ArgumentParser(prog="query", description="Ask questions over a PDF.")
    parser.add_argument("--pdf", required=True, help="PDF file or directory of PDFs")
    parser.add_argument("--question", required=True)
    parser.add_argument("--retriever", choices=RETRIEVERS, default="bm25")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-words", type=int, default=150)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("--no-answer", action="store_true", help="show chunks only")
    args = parser.parse_args()

    chunks = load_pdf(args.pdf, chunk_words=args.chunk_words, overlap=args.overlap)
    if not chunks:
        raise SystemExit("No extractable text found (is this a scanned/image PDF?)")

    retriever = RETRIEVERS[args.retriever]()
    retriever.index(chunks)
    hits = retriever.retrieve(args.question, args.top_k)

    print(f"\nRetrieved {len(hits)} chunks from {len(chunks)} total:")
    for h in hits:
        print(f"  [{h.metadata['title']}] {h.text[:90].strip()}...")

    if not args.no_answer:
        print(f"\nQ: {args.question}")
        print(f"A: {answer(args.question, hits)}")

    sources = list(dict.fromkeys(h.metadata["title"] for h in hits))
    print("\nSources:")
    for src in sources:
        print(f"  - {src}")


if __name__ == "__main__":
    main()
