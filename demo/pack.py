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
    challenge = json.loads(read("challenge.json"))
    details = json.loads(read("challenge_results.json"))
    digest2 = sha256(json.dumps([records, challenge], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if details["digest"] != digest2 or any(set(c["expected"]) - ids for c in challenge):
        raise ValueError("挑战集已变更，请核对证据后运行 python demo/lab.py eval --suite challenge")
    depth = json.loads(read("depth.json"))
    challenge_depth = json.loads(read("challenge_depth.json"))
    if depth["digest"] != digest or challenge_depth["digest"] != digest2:
        raise ValueError("计时对照已过期，请对相应题集重新运行 demo/depth.py")
    payload = {"docs": records, "report": bench, "challenge": details,
               "measures": json.loads(read("measure_rules.json")),
               "depth": depth["summary"], "challengeDepth": challenge_depth["summary"]}
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = (read("template.html")
            .replace("/* STYLES */", read("style.css") + "\n" + read("audit.css"))
            .replace("/* RETRIEVAL */", read("search.js"))
            .replace("/* APPLICATION */", read("ui.js"))
            .replace("/* AUDIT */", read("audit.js"))
            .replace("__BUNDLE__", data.replace("<", "\\u003c")))
    (HERE / "index.html").write_text(html, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build()
