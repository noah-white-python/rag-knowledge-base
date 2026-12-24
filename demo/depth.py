"""Time the same queries with three different cross-encoder candidate budgets."""
import argparse
import json
import math
from time import perf_counter
import lab


def summarize(rows):
    normal = [r for r in rows if r["expected"]]
    times = sorted(row["ms"] for row in rows)
    return {
        "n": len(rows), "answerable": len(normal),
        "hit1": sum(row["rank"] == 1 for row in normal),
        "hit5": sum(row["rank"] is not None for row in normal),
        "falseRejections": sum(row["rejected"] for row in normal),
        "rejected": sum(not row["expected"] and row["rejected"] for row in rows),
        "p50": times[math.ceil(.5 * len(times)) - 1],
        "p95": times[math.ceil(.95 * len(times)) - 1],
    }


def measure(pipe, case, depth):
    from pipeline import low_confidence
    q = case["question"]
    start = perf_counter()
    candidates = pipe.retriever.search(q)[:depth]
    top = pipe.reranker.rerank(q, candidates, 5)
    ms = round((perf_counter() - start) * 1000, 1)
    ids = list(map(lab.record_id, top))
    rank = next((i for i, key in enumerate(ids, 1) if key in case["expected"]), None)
    return {**case, "top": ids, "rank": rank, "ms": ms,
            "rejected": not top or low_confidence(top)}


def main():
    parser = argparse.ArgumentParser(description="复测不同候选深度下的检索与重排延迟")
    parser.add_argument("--suite", choices=("dev", "challenge"), default="dev")
    challenge = parser.parse_args().suite == "challenge"
    inputs = "challenge.json" if challenge else "cases.json"
    output = "challenge_depth.json" if challenge else "depth.json"
    if lab.config.RERANK_CANDIDATES < 20 or lab.config.FINAL_TOP_K != 5:
        raise ValueError("请至少召回 20 条候选，并保留 5 条重排结果")
    pipe = lab.pipeline()
    cases = lab.load(inputs)
    depths = [5, 10, 20]
    runs = {k: [] for k in depths}
    for k in depths:
        measure(pipe, {"question": "如何构建数据集？", "expected": []}, k)
    for i, case in enumerate(cases):
        # Rotate the order to avoid always running one specific depth first.
        offset = i % len(depths)
        for k in depths[offset:] + depths[:offset]:
            runs[k].append(measure(pipe, case, k))
        print(f"{i+1}/{len(cases)}", flush=True)
    report = {
        "digest": lab.digest(inputs), "threshold": lab.config.LOW_RELEVANCE_THRESHOLD,
        "summary": {k: summarize(runs[k]) for k in depths}, "rows": runs,
    }
    (lab.HERE / output).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(report["summary"])


if __name__ == "__main__":
    main()
