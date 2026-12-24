"""Build one portable HTML from the UI, public notes and measured runs. Stdlib only."""
import json
from pathlib import Path
from hashlib import sha256

HERE = Path(__file__).resolve().parent


def read(name):
    return (HERE / name).read_text(encoding="utf-8")


def build():
    records = json.loads(read("records.json"))
    cases = json.loads(read("cases.json"))
    bench = json.loads(read("benchmark.json")) if (HERE / "benchmark.json").is_file() else None
    ids = {r["id"] for r in records}
    if len(ids) != len(records) or any(set(c["expected"]) - ids for c in cases):
        raise ValueError("证据 ID 重复或评测引用不存在")
    digest = sha256(json.dumps([records, cases], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if bench and bench["digest"] != digest:
        raise ValueError("语料或评测集已更新，请先运行 python demo/lab.py eval")
    data = json.dumps({"docs": records, "report": bench}, ensure_ascii=False, separators=(",", ":"))
    html = (read("template.html")
            .replace("/* STYLES */", read("style.css"))
            .replace("/* RETRIEVAL */", read("search.js"))
            .replace("/* APPLICATION */", read("ui.js"))
            .replace("__BUNDLE__", data.replace("<", "\\u003c")))
    (HERE / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build()
