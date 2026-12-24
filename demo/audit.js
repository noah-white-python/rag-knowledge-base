/* Local JSONL checks. Only row numbers and rule results survive the scan. */
(() => {
  "use strict";

  const maxBytes = 5 * 1024 * 1024;
  const maxLines = 50000;
  const rules = { minQuestion: 5, minAnswer: 10, maxAnswer: 2000, minHanRatio: 0.5 };
  const sample = [
    ["如何保存电子笔记？", "在编辑器中选择保存，并检查右上角的同步状态。"],
    ["怎样预约自习室？", "打开校园服务平台，选择日期、时间和空余座位。"],
    ["如何保存电子笔记?", " 在编辑器中选择保存，并检查右上角的同步状态。 "],
    ["怎样打印双面文件？", "在打印设置中选中双面打印，并确认纸张方向。"],
    ["几点？", "自习室在工作日上午八点开放。"],
    ["怎么批量整理照片？", "先按拍摄月份建立文件夹，再将照片按日期归档。"],
    ["怎么导出表格？", "选择导出。"],
    ["便签在哪里查看？", ""],
    ["如何更换主题色？", "Choose a color in the settings panel."],
    ["怎样快速定位章节？", "点击左侧目录中的章节名，正文会滚动到相应位置。"],
    ["怎样预约自习室？", "也可以前往图书馆服务台登记预约。"],
    ["怎么查询借阅记录？", "在图书馆主页登录，打开个人中心查看借阅历史。"],
  ]
    .map(([question, answer]) => JSON.stringify({ question, answer }))
    .join("\n");

  function clean(value) {
    if (typeof value !== "string") return "";
    // Match clean_text in legal-sft-dataset, including Python whitespace semantics.
    return value
      .normalize("NFKC")
      .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, "")
      .replace(/\p{White_Space}+/gu, " ")
      .replace(/^ | $/g, "");
  }

  function inspect(text) {
    const stats = { total: 0, malformed: 0, missing: 0, duplicates: 0, quality: 0, kept: 0 };
    const issues = [];
    const seen = new Map();
    function flag(line, stage, reasons, firstLine) {
      stats[stage]++;
      const item = { line, stage, reasons };
      if (firstLine) item.firstLine = firstLine;
      issues.push(item);
    }
    // A trailing terminator closes a line. Blank physical lines are flagged separately.
    text = text.replace(/^\ufeff/, "");
    if (!text.trim()) throw new Error("文件没有可检查的数据，请选择包含问答的 JSONL。");
    const lines = text.matchAll(/([^\r\n]*)(?:\r\n?|\n|$)/g);
    for (const [match, raw] of lines) {
      if (!match) continue;
      const line = ++stats.total;
      if (line > maxLines) throw new Error("超过 50,000 行，请先拆分文件。");
      if (!raw.trim()) {
        flag(line, "malformed", ["空行"]);
        continue;
      }
      let data;
      try {
        data = JSON.parse(raw);
      } catch {
        flag(line, "malformed", ["JSON 语法错误"]);
        continue;
      }
      if (!data || typeof data !== "object" || Array.isArray(data)) {
        flag(line, "malformed", ["每行应为一个 JSON 对象"]);
        continue;
      }
      const useQA = Object.hasOwn(data, "question") || Object.hasOwn(data, "answer");
      const q = clean(useQA ? data.question : data.instruction);
      const a = clean(useQA ? data.answer : data.output);
      if (!q || !a) {
        const missing = [];
        if (!q) missing.push("问题为空或非文本");
        if (!a) missing.push("答案为空或非文本");
        flag(line, "missing", missing);
        continue;
      }
      // clean() removes this separator, keeping (q, a) pairs unambiguous.
      const key = q + "\x01" + a;
      if (seen.has(key)) {
        flag(line, "duplicates", ["问答对重复"], seen.get(key));
        continue;
      }
      seen.set(key, line);
      const problems = [];
      const len = Array.from(a).length;
      if (Array.from(q).length < rules.minQuestion) problems.push("问题不足 5 字符");
      if (len < rules.minAnswer) problems.push("答案不足 10 字符");
      if (len > rules.maxAnswer) problems.push("答案超过 2,000 字符");
      if ((a.match(/[\u4e00-\u9fff]/g) || []).length < len * rules.minHanRatio) {
        problems.push("答案汉字占比不足 50%");
      }
      if (problems.length) flag(line, "quality", problems);
      else stats.kept++;
    }
    return {
      version: 1,
      rules: {
        ...rules,
        normalization: "NFKC",
        exactPairDedup: true,
        minhash: false,
        modelScoring: false,
      },
      stats,
      issues,
    };
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { inspect, sample, clean };
    return;
  }
  const root = document.getElementById("audit");
  if (!root) return;
  const get = (selector) => root.querySelector(selector);
  const fmt = (n) => n.toLocaleString("zh-CN");
  const phases = {
    malformed: "格式检查",
    missing: "缺失检查",
    duplicates: "精确去重",
    quality: "质量过滤",
  };

  root.innerHTML = [
    '<div class="section-top"><div><div class="eyebrow">LOCAL DATA CHECK</div>',
    "<h1>数据体检</h1><p>检查中文问答中的重复与缺失，按行号定位问题。文件仅在浏览器内处理。</p></div>",
    '<button class="plain" id="audit-export"><svg width="16" height="16" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8" fill="none" aria-hidden="true"><path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/></svg>导出匿名报告</button></div>',
    '<div class="audit-grid">',
    '<article class="board audit-input"><h2>检查一份 JSONL</h2>',
    '<input type="file" id="audit-file" accept=".jsonl,.ndjson" hidden>',
    '<div class="audit-drop"><svg width="32" height="32" viewBox="0 0 32 32" aria-hidden="true" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8"><path d="M4 10V7a2 2 0 0 1 2-2h7l4 4h9a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V10h10M16 23V14m-4 4 4-4 4 4"/></svg>',
    "<b>拖放一个文件到这里</b><small>UTF-8 · 最大 5 MiB · 最多 50,000 行</small>",
    '<div><button class="plain" id="audit-browse">选择文件</button>',
    '<button class="plain" id="audit-sample">试用示例</button></div></div>',
    '<p class="audit-error" role="alert" hidden></p>',
    '<p class="note">每行一个对象，使用 <code>question / answer</code> 或 <code>instruction / output</code> 字段。</p>',
    "<details><summary>查看示例格式</summary><pre></pre></details></article>",
    '<article class="board audit-results"><div class="line"><h2>分步结果</h2><span class="tag" id="audit-source"></span></div>',
    '<div class="audit-totals" aria-live="polite"></div><div id="audit-bars"></div>',
    '<p class="note">先规范化全半角和空白，再按完整问答对去重。问题至少 5 字符，答案 10 至 2,000 字符且汉字占比至少 50%。未执行 MinHash 近似去重和模型评分。</p>',
    '<div class="audit-links"><span>核对规则</span><button data-doc="normalize">规范化 ↗</button>',
    '<button data-doc="exact-dedup">精确去重 ↗</button><button data-doc="length-gate">质量过滤 ↗</button></div></article></div>',
    '<article class="board audit-list"><div class="line"><h2>异常明细</h2>',
    '<select aria-label="按处理阶段筛选"></select></div>',
    '<p class="note">仅显示行号和原因。每行只在首次未通过的阶段计入剔除数，质量过滤可同时命中多条规则。</p>',
    "<table><thead><tr><th>行号</th><th>处理阶段</th><th>原因</th></tr></thead><tbody></tbody></table>",
    '<div class="audit-pages"><span></span><button class="plain" id="audit-prev">上一页</button><button class="plain" id="audit-next">下一页</button></div></article>',
  ].join("");
  get("pre").textContent = sample.split("\n")[0];

  const select = get("select");
  const pageSize = 8;
  let page = 0,
    generation = 0,
    report;
  function renderPage() {
    const rows = select.value
      ? report.issues.filter((i) => i.stage === select.value)
      : report.issues;
    const start = page * pageSize;
    const body = get("tbody");
    body.replaceChildren();
    for (const issue of rows.slice(start, start + pageSize)) {
      const row = body.insertRow();
      row.insertCell().textContent = fmt(issue.line);
      row.insertCell().textContent = phases[issue.stage];
      row.insertCell().textContent =
        issue.reasons.join("、") +
        (issue.firstLine ? "，首次出现于第 " + fmt(issue.firstLine) + " 行" : "");
    }
    if (!rows.length) {
      const empty = body.insertRow().insertCell();
      empty.colSpan = 3;
      empty.textContent = "该范围内没有异常。";
    }
    get(".audit-pages span").textContent =
      "共 " +
      fmt(rows.length) +
      " 行" +
      (rows.length
        ? " · 第 " + (page + 1) + " / " + Math.ceil(rows.length / pageSize) + " 页"
        : "");
    get("#audit-prev").disabled = page === 0;
    get("#audit-next").disabled = start + pageSize >= rows.length;
  }
  function render(result, source) {
    report = result;
    const s = result.stats;
    const percent = (n) => ((100 * n) / s.total).toFixed(1) + "%";
    get("#audit-source").textContent = source;
    get(".audit-totals").innerHTML = [
      ["原始行数", fmt(s.total)],
      ["剔除", fmt(s.total - s.kept)],
      ["保留", fmt(s.kept)],
      ["保留率", percent(s.kept)],
    ]
      .map(([label, n]) => "<div>" + label + "<strong>" + n + "</strong></div>")
      .join("");
    let left = s.total;
    select.replaceChildren(new Option("全部异常", ""));
    get("#audit-bars").innerHTML = Object.entries(phases)
      .map(([key, label]) => {
        const before = left;
        left -= s[key];
        select.add(new Option(label + " (" + s[key] + ")", key));
        return (
          '<div class="audit-stage"><span>' +
          label +
          '</span><span class="audit-track"><b style="width:' +
          percent(left) +
          '"></b></span><span>' +
          fmt(before) +
          " → " +
          fmt(left) +
          "</span><small>减 " +
          fmt(s[key]) +
          "</small></div>"
        );
      })
      .join("");
    page = 0;
    renderPage();
  }

  const input = get("#audit-file");
  const drop = get(".audit-drop");
  const error = get(".audit-error");
  const browse = get("#audit-browse");
  async function load(files) {
    const serial = ++generation;
    error.hidden = true;
    browse.textContent = "检查中…";
    try {
      if (files.length !== 1) throw new Error("请每次选择一个文件。");
      const file = files[0];
      if (!/\.(?:jsonl|ndjson)$/i.test(file.name))
        throw new Error("请选择 .jsonl 或 .ndjson 文件。");
      if (file.size > maxBytes) throw new Error("文件超过 5 MiB，请先拆分。");
      let text;
      try {
        text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
      } catch {
        throw new Error("无法读取文件，请检查文件和 UTF-8 编码。");
      }
      if (generation === serial) render(inspect(text), "本地文件");
    } catch (err) {
      if (generation === serial) {
        error.textContent = err.message + " 仍显示上次结果。";
        error.hidden = false;
      }
    } finally {
      if (generation === serial) browse.textContent = "选择文件";
    }
  }
  function demo() {
    generation++;
    browse.textContent = "选择文件";
    error.hidden = true;
    render(inspect(sample), "合成示例");
  }
  input.onchange = () => {
    if (input.files.length) load(Array.from(input.files));
    input.value = "";
  };
  browse.onclick = () => input.click();
  get("#audit-sample").onclick = demo;
  drop.ondragover = (e) => {
    e.preventDefault();
    drop.classList.add("audit-over");
  };
  drop.ondragleave = () => drop.classList.remove("audit-over");
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove("audit-over");
    load(Array.from(e.dataTransfer.files));
  };
  select.onchange = () => {
    page = 0;
    renderPage();
  };
  get("#audit-prev").onclick = () => {
    page--;
    renderPage();
  };
  get("#audit-next").onclick = () => {
    page++;
    renderPage();
  };
  get("#audit-export").onclick = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
    );
    a.download = "tracebase-audit.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 3000);
  };
  demo();
})();
