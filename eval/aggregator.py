from statistics import fmean

import numpy as np

from eval.tracer import Trace

_METRICS = [
    "hit_rate",
    "context_precision",
    "context_recall",
    "exact_match",
    "f1",
    "faithfulness",
]


def _percentiles(values: list[float]) -> dict[str, float]:
    arr = np.array(values)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


def aggregate(
    traces: list[Trace], scores: list[dict], retriever: str, top_k: int, timestamp: str
) -> dict:
    result = {
        "retriever": retriever,
        "top_k": top_k,
        "n": len(traces),
        "timestamp": timestamp,
    }
    for metric in _METRICS:
        present = [s[metric] for s in scores if metric in s]
        if present:
            result[metric] = fmean(present)
    result["latency_ms"] = {
        "retrieval": _percentiles([t.retrieval_ms for t in traces]),
        "generation": _percentiles([t.generation_ms for t in traces]),
        "total": _percentiles([t.total_ms for t in traces]),
    }
    return result
