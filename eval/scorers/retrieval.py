from collections.abc import Collection


def hit_rate_at_k(retrieved_ids: Collection[str], gold_ids: Collection[str]) -> float:
    return 1.0 if set(retrieved_ids) & set(gold_ids) else 0.0


def context_precision_at_k(
    retrieved_ids: Collection[str], gold_ids: Collection[str]
) -> float:
    if not retrieved_ids:
        return 0.0
    hits = len(set(retrieved_ids) & set(gold_ids))
    return hits / len(retrieved_ids)


def context_recall_at_k(
    retrieved_ids: Collection[str], gold_ids: Collection[str]
) -> float:
    if not gold_ids:
        return 0.0
    hits = len(set(retrieved_ids) & set(gold_ids))
    return hits / len(gold_ids)
