"""Reproduce the dataset evidence demo with the project's own retrieval pipeline."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import config

# A separate directory keeps all demo builds away from the user's main index.
config.CHROMA_DIR = Path(os.getenv("RAG_DEMO_INDEX") or HERE / "chroma_db")
if config.CHROMA_DIR.resolve() == (config.ROOT_DIR / "chroma_db").resolve():
    raise ValueError("演示索引不能与主索引共用目录")
config.CHUNKS_FILE = config.CHROMA_DIR / "chunks.json"
MODES = ["BM25", "BGE", "RRF", "Rerank"]
MEASURES = json.loads((HERE / "measure_rules.json").read_text(encoding="utf-8"))


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def digest(cases="cases.json"):
    data = [load("records.json"), load(cases)]
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def corpus():
    from chunker import chunk_document
    chunks = []
    for doc in load("records.json"):
        if not re.fullmatch("[a-z0-9-]+", doc["id"]):
            raise ValueError("Invalid ID")
        doc_chunks = chunk_document({
            "source": doc["id"] + ".md",
            "text": f"# {doc['title']}\n{doc['text']}",
        })
        if len(doc_chunks) != 1:
            raise ValueError(f"每条笔记需要对应一个块，请拆分 {doc['id']}")
        chunks.extend(doc_chunks)
    if len({c["id"] for c in chunks}) != len(chunks):
        raise ValueError("Duplicate ID")
    return chunks


def build():
    import chromadb
    from index_store import write_index
    from sentence_transformers import SentenceTransformer
    chunks = corpus()
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    name = write_index(client, SentenceTransformer(config.EMBEDDING_MODEL), chunks)
    print(f"已建立独立演示索引，共 {len(chunks)} 块，集合 {name}")


def pipeline():
    if not config.CHUNKS_FILE.is_file():
        build()
    from pipeline import RAGPipeline
    pipe = RAGPipeline()
    if pipe.retriever.chunks != corpus():
        raise RuntimeError("证据库已经变化，请先运行 python demo/lab.py build")
    return pipe


def record_id(chunk):
    return chunk["source"].removesuffix(".md")


def missing_measure(question, evidence):
    """Look for a requested statistic that the selected evidence does not report."""
    for rule in MEASURES:
        if re.search(rule["pattern"], question, re.I | re.ASCII) and not any(
                re.search(rule["evidence"], text, re.I | re.ASCII) for text in evidence):
            return rule["metric"]
    return None


def retrieve(pipe, question, generate=False):
    """Time retrieval and optional verified generation separately from HTTP waiting."""
    from pipeline import NO_EVIDENCE, NOT_VERIFIED, checked_answer, low_confidence
    start = perf_counter()
    chunks = pipe.retrieve(question)
    retrieved = perf_counter()
    # The excerpt mode displays only the first document. Generation sees all selected chunks.
    evidence = chunks if generate else chunks[:1]
    missing = missing_measure(question, [c.get("text", "") for c in evidence])
    rejected = not chunks or low_confidence(chunks) or missing is not None
    answer = None
    if generate and not rejected:
        answer = checked_answer(question, chunks, [])
        if answer in (NO_EVIDENCE, NOT_VERIFIED):
            rejected, answer = True, None
    finish = perf_counter()
    return {
        "rows": [{"id": record_id(c), "score": round(c["rerank_score"], 6)} for c in chunks],
        "refused": rejected, "answer": answer, "missing": missing,
        "candidate_limit": config.RERANK_CANDIDATES,
        "retrieval_ms": round((retrieved - start) * 1000, 1),
        "generation_ms": round((finish - retrieved) * 1000, 1) if generate else 0,
        "ms": round((finish - start) * 1000, 1),
    }


def metrics(rows, mode):
    normal = [r for r in rows if r["expected"]]
    ranks = [r["ranks"][mode] for r in normal]
    return {
        "hit1": sum(x == 1 for x in ranks),
        "hit5": sum(x is not None for x in ranks),
        "mrr5": round(sum(1 / x for x in ranks if x) / len(normal), 4),
    }


def bench(pipe, suite="dev"):
    from pipeline import low_confidence
    inputs, output = ("challenge.json", "challenge_results.json") if suite == "challenge" else ("cases.json", "benchmark.json")
    cases, rows, timings = load(inputs), [], []
    retr = pipe.retriever
    if config.FINAL_TOP_K != 5:
        raise ValueError("本组评测固定使用 Top 5")
    # Warm both neural models before timing. No LLM, no model load in timings.
    pipe.retrieve("数据集如何构建？")
    for i, c in enumerate(cases, 1):
        q = c["question"]
        bm = [retr.chunk_by_id[k] for k in retr.bm25_search(q, 5)]
        vec = [retr.chunk_by_id[k] for k in retr.vector_search(q, 5)]
        t = perf_counter()
        fused = retr.search(q)
        reranked = pipe.reranker.rerank(q, fused, 5)
        ms = round((perf_counter() - t) * 1000, 1)
        timings.append(ms)
        top = {name: list(map(record_id, items)) for name, items in
               zip(MODES, [bm, vec, fused[:5], reranked], strict=True)}
        ranks = {name: next((rank for rank, key in enumerate(ids, 1)
                             if key in c["expected"]), None) for name, ids in top.items()}
        score = reranked[0]["rerank_score"] if reranked else None
        rows.append({**c, "ranks": ranks, "top": top, "ms": ms,
                     "bestScore": round(score, 6) if score is not None else None,
                     "rejected": not reranked or low_confidence(reranked)})
        print(f"[{i}/{len(cases)}] {q} {ranks} {ms} ms", flush=True)
    results = {
        "digest": digest(inputs), "modes": MODES, "n": len(cases),
        "answerable": sum(bool(c["expected"]) for c in cases),
        "summary": {mode: metrics(rows, mode) for mode in MODES},
        "threshold": config.LOW_RELEVANCE_THRESHOLD,
        "rejected": sum(r["rejected"] and not r["expected"] for r in rows),
        "falseRejections": sum(r["rejected"] and bool(r["expected"]) for r in rows),
        "p50": sorted(timings)[math.ceil(len(rows) * .50) - 1],
        "p95": sorted(timings)[math.ceil(len(rows) * .95) - 1],
        "rows": rows,
    }
    (HERE / output).write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in results.items() if k != "rows"})


def main():
    ap = argparse.ArgumentParser(description="数据集质检问答实验")
    ap.add_argument("action", choices=("build", "eval", "ask", "serve"))
    ap.add_argument("question", nargs="?")
    ap.add_argument("--suite", choices=("dev", "challenge"), default="dev", help="选择评测题集")
    ap.add_argument("--candidates", type=int, choices=(5, 10, 20),
                    help="ask 或 serve 的重排候选上限，默认 20")
    ap.add_argument("--generate", action="store_true", help="启用 DeepSeek 生成与核验，可能产生多次调用费用")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="启动本地服务后打开浏览器")
    args = ap.parse_args()
    if args.candidates is not None:
        if args.action not in ("ask", "serve"):
            ap.error("--candidates 仅用于 ask 或 serve，计时对照请使用 demo/depth.py")
        config.RERANK_CANDIDATES = args.candidates
    if args.generate and args.action not in ("ask", "serve"):
        ap.error("--generate 仅用于 ask 或 serve")
    if args.generate and config.DEEPSEEK_API_KEY in ("", "sk-your-key-here"):
        ap.error("请先在本地 .env 配置 DEEPSEEK_API_KEY")
    if args.action == "ask" and not (args.question or "").strip():
        ap.error("ask 后应提供问题")
    if args.action == "serve" and not 0 <= args.port <= 65535:
        ap.error("端口应在 0 至 65535 之间，0 表示自动分配")
    if args.action == "build":
        return build()
    pipe = pipeline()
    if args.action == "eval":
        return bench(pipe, args.suite)
    if args.action == "serve":
        from local_server import serve
        try:
            return serve(lambda q: retrieve(pipe, q, args.generate), args.generate, args.port, args.open)
        except OSError as exc:
            ap.error(f"服务启动失败，请检查演示文件及端口，或使用 --port 0。{exc}")
        except ValueError as exc:
            ap.error(str(exc))
    result = retrieve(pipe, args.question.strip(), args.generate)
    docs = {r["id"]: r for r in load("records.json")}
    if result["refused"]:
        print("证据不足，暂不回答。")
    else:
        print(result["answer"] or docs[result["rows"][0]["id"]]["text"])
        for i, row in enumerate(result["rows"], 1):
            d = docs[row["id"]]
            print(f"[{i}] {d['title']}  {row['score']:.4f}  {d['url']}")


if __name__ == "__main__":
    main()
