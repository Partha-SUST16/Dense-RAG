import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from eval.aggregator import aggregate
from eval.dataset import load_testcases
from eval.scorers.answer import exact_match, f1
from eval.scorers.faithfulness import faithfulness
from eval.scorers.retrieval import (
    context_precision_at_k,
    context_recall_at_k,
    hit_rate_at_k,
)
from eval.tracer import run_trace
from retrieval.registry import RETRIEVERS

RUNS_DIR = Path("runs")


def score_trace(trace, tc, top_k, use_judge):
    s = {
        "hit_rate": hit_rate_at_k(trace.retrieved_ids, tc.gold_chunk_ids),
        "context_precision": context_precision_at_k(
            trace.retrieved_ids, tc.gold_chunk_ids
        ),
        "context_recall": context_recall_at_k(trace.retrieved_ids, tc.gold_chunk_ids),
        "exact_match": exact_match(trace.answer, tc.gold_answer),
        "f1": f1(trace.answer, tc.gold_answer),
    }
    if use_judge:
        s["faithfulness"] = faithfulness(trace.answer, trace.retrieved_chunks)
    return s


def main() -> None:
    parser = argparse.ArgumentParser(prog="eval")
    parser.add_argument("--dataset", default="hotpotqa")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="hybrid")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()

    chunks, testcases = load_testcases(args.n, args.seed)
    retriever = RETRIEVERS[args.retriever]()
    retriever.index(chunks)

    traces, scores = [], []
    for i, tc in enumerate(testcases, 1):
        trace = run_trace(retriever, tc, args.top_k)
        traces.append(trace)
        scores.append(score_trace(trace, tc, args.top_k, not args.no_judge))
        print(f"  [{i}/{len(testcases)}] {tc.question[:60]}")

    timestamp = datetime.now(timezone.utc).isoformat()
    result = aggregate(traces, scores, args.retriever, args.top_k, timestamp)

    RUNS_DIR.mkdir(exist_ok=True)
    stamp = timestamp.replace(":", "").replace("-", "")[:15]
    (RUNS_DIR / f"{args.retriever}_{stamp}.json").write_text(json.dumps(result, indent=2))
    (RUNS_DIR / "latest.json").write_text(json.dumps(result, indent=2))

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
