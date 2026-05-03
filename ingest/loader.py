from dataclasses import dataclass

from datasets import load_dataset

from ingest.chunk import Chunk, make_chunk_id

CACHE_DIR = "./hotpot_data"


@dataclass(frozen=True, slots=True)
class RawExample:
    question: str
    answer: str
    gold_titles: tuple[str, ...]


def load_hotpotqa(n: int, seed: int) -> tuple[list[Chunk], list[RawExample]]:
    """Sample n HotpotQA (distractor) questions and build one deduped global corpus.

    Returns the corpus chunks and the per-question records (question, answer, gold
    paragraph titles). HotpotQA stores context/supporting_facts as parallel lists.
    """
    ds = load_dataset(
        "hotpotqa/hotpot_qa", "distractor", split="validation", cache_dir=CACHE_DIR
    )
    ds = ds.shuffle(seed=seed).select(range(n))

    chunks_by_id: dict[str, Chunk] = {}
    examples: list[RawExample] = []

    for row in ds:
        context = row["context"]
        for title, sentences in zip(context["title"], context["sentences"]):
            cid = make_chunk_id(title)
            if cid not in chunks_by_id:  # keep-first dedupe by title
                chunks_by_id[cid] = Chunk(
                    id=cid, text=" ".join(sentences), metadata={"title": title}
                )

        gold_titles = tuple(dict.fromkeys(row["supporting_facts"]["title"]))
        examples.append(
            RawExample(
                question=row["question"], answer=row["answer"], gold_titles=gold_titles
            )
        )

    return list(chunks_by_id.values()), examples
