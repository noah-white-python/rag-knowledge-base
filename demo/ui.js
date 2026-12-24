"use strict";
const $ = (s) => document.querySelector(s);
const bundle = JSON.parse($("#bundle").textContent);
const { docs } = bundle;
let report = bundle.report;
const byId = new Map(docs.map((d) => [d.id, d]));
const mode = document.documentElement.dataset.mode;
const offline = mode === "static";
const runSearch = makeSearch(docs, bundle.measures);
const countFiles = new Set(docs.map((d) => d.url.split("#")[0])).size;
const esc = (v) =>
  String(v)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
const num = (v) => String(v).padStart(2, "0");
const filename = (d) => d.url.split("/").slice(7).join("/").split("#")[0];
const lineNo = (d) => d.url.split("#")[1]?.replaceAll("L", "") || "";
const srcLink = (d) =>
  d.url.startsWith("https://github.com/noah-white-python/legal-sft-dataset/blob/")
    ? esc(d.url.replace(".md#", ".md?plain=1#"))
    : "#";
const ext = 'target="_blank" rel="noopener noreferrer"';
const shapes = {
  search: '<circle cx="10.5" cy="10.5" r="7.3"/><path d="m16 16 5 5"/>',
  arrow: '<path d="M4 12h16m-7-7 7 7-7 7"/>',
  next: '<path d="m9 6 6 6-6 6"/>',
  out: '<path d="M14 4h6v6M20 4 9 15M10 4H5a1 1 0 0 0-1 1v14a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-5"/>',
  x: '<path d="m6 6 12 12M18 6 6 18"/>',
  copy: '<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M15 5V4a1 1 0 0 0-1-1H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2"/>',
  answer: '<path d="M9 3q1.1 8 8 9-7 1-8 9-1-8-8-9 7-1 8-9Zm10 0v6m-3-3h6m-4 11v4m-2-2h4"/>',
  papers: '<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 2"/>',
  download: '<path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/>',
  git: '<path fill="currentColor" stroke="none" d="M12 .8a11.5 11.5 0 0 0-3.64 22.4c.58.11.79-.25.79-.55v-2.13c-3.22.7-3.89-1.35-3.89-1.35-.53-1.34-1.29-1.7-1.29-1.7-1.06-.72.08-.7.08-.7 1.17.08 1.79 1.2 1.79 1.2 1.04 1.79 2.73 1.28 3.4.98.11-.75.41-1.27.74-1.56-2.56-.29-5.26-1.28-5.26-5.7 0-1.26.46-2.3 1.2-3.1-.12-.29-.52-1.47.12-3.06 0 0 .98-.31 3.17 1.18a11 11 0 0 1 5.78 0c2.19-1.49 3.16-1.18 3.16-1.18.65 1.59.25 2.77.13 3.06.75.8 1.2 1.84 1.2 3.1 0 4.43-2.7 5.4-5.28 5.69.42.36.78 1.07.78 2.16v3.1c0 .31.21.67.8.55A11.5 11.5 0 0 0 12 .8Z"/>',
};
function icon(name, size = 18) {
  return (
    '<svg viewBox="0 0 24 24" width="' +
    size +
    '" height="' +
    size +
    '" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    shapes[name] +
    "</svg>"
  );
}
document
  .querySelectorAll("[data-icon]")
  .forEach((e) => (e.innerHTML = icon(e.dataset.icon, e.dataset.icon === "search" ? 21 : 17)));
$("#status").textContent = offline
  ? "浏览器本地运行"
  : mode === "generate"
    ? "联网生成"
    : "本地模型";
$("#intro").textContent =
  mode === "generate"
    ? "提交后，问题和证据会发给 DeepSeek，可能产生费用。"
    : "在 " +
      countFiles +
      " 份项目文件、" +
      docs.length +
      " 条证据中，追溯中文法律 SFT 数据的清洗、评分与发布过程。";
$("#footnote").textContent = offline
  ? "浏览器内检索与摘录 · 不调用大模型"
  : mode === "generate"
    ? "BGE 混合检索与重排 · DeepSeek 生成"
    : "BGE 混合检索与重排 · 本地摘录";
const examples = [
  ["清洗明细", "近似去重多删了多少条？"],
  ["两种 4 分门槛", "综合分和复杂度都用 4 分作门槛，有什么区别？"],
  ["合成样本归属", "合成的 998 条算进 19,332 条了吗？"],
  ["测试集划分", "测试集默认留多少条？"],
  ["试试拒答", "人工复核的准确率是多少？"],
];
$("#examples").innerHTML = examples
  .map(
    ([name, q], i) =>
      '<button type="button" title="' +
      esc(q) +
      '" data-example="' +
      i +
      '">' +
      esc(name) +
      "</button>",
  )
  .join("");
function wave() {
  const c = $("#wave"),
    ctx = c.getContext("2d"),
    w = c.clientWidth,
    h = c.clientHeight;
  if (!w || !h) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  c.width = w * dpr;
  c.height = h * dpr;
  ctx.scale(dpr, dpr);
  const x0 = w * (w < 700 ? 0.44 : 0.38),
    width = w - x0,
    columns = Math.ceil(width / 6);
  ctx.globalCompositeOperation = "lighter";
  for (let j = 0; j < 51; j++) {
    const t = j / 50;
    for (let k = 0; k <= columns; k++) {
      const x = k / columns;
      const y =
        h *
        (0.49 +
          0.44 * (t - 0.5) +
          0.14 * Math.sin(x * 6.3 - t * 4 + 0.3) +
          0.192 * Math.sin(x * 8.1 + 1.5 * t - 0.52) -
          0.16 * x);
      const fade = Math.min(1, x * 2.3) * Math.max(0, 1 - Math.abs(0.48 - t) * 1.92);
      const v = (Math.sin(t * 4 + x * 12) + 1) / 2;
      const a = (0.12 + 0.56 * v) * fade * (w < 700 ? 0.43 : 1);
      ctx.fillStyle =
        "rgba(" + Math.round(43 + 140 * v) + ",242," + Math.round(187 - v * 92) + "," + a + ")";
      ctx.beginPath();
      ctx.arc(x0 + x * width, y, 0.72 + v * 0.67, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}
new ResizeObserver(wave).observe($("#wave"));
const views = ["ask", "audit", "library", "bench"];
function show(view, update = true) {
  if (!views.includes(view)) view = "ask";
  for (const v of views) $("#" + v).hidden = v !== view;
  if (update && location.hash !== "#" + view) history.pushState(null, "", "#" + view);
  document.querySelectorAll("nav button").forEach((b) => {
    b.classList.toggle("on", b.dataset.view === view);
    b.setAttribute("aria-current", b.dataset.view === view ? "page" : "false");
  });
  window.scrollTo(0, 0);
}
window.addEventListener("popstate", () => {
  $("#detail").close();
  show(location.hash.slice(1), false);
});
function dialog(tag, html) {
  $("#dialogInner").innerHTML =
    '<div class="line"><span class="tag">' +
    esc(tag) +
    '</span><button type="button" class="close" aria-label="关闭">' +
    icon("x") +
    "</button></div>" +
    html;
  if (!$("#detail").open) $("#detail").showModal();
  $("#detail").scrollTop = 0;
}
function evidence(d) {
  dialog(
    d.category,
    "<h2>" +
      esc(d.title) +
      "</h2><p>" +
      esc(d.text) +
      '</p><hr><b>核对原始文件</b><span class="code">' +
      esc(d.url.split("/").slice(7).join("/").split("#")[0]) +
      " · " +
      esc(lineNo(d)) +
      ' 行</span><p class="note">上文按公开项目材料整理，内容经过归纳。原文固定在提交 39e4df9。</p><a class="plain" href="' +
      srcLink(d) +
      '" ' +
      ext +
      ">在 GitHub 查看对应行 " +
      icon("out", 15) +
      "</a>",
  );
}
$("#detail").addEventListener("click", (e) => {
  if (e.target === $("#detail") || e.target.closest(".close")) $("#detail").close();
});
function flow(doc) {
  if (!doc || doc.id !== "filter-funnel") return "";
  const nums = [...doc.text.matchAll(/\d{1,2},\d{3}/g)].map((m) => m[0]);
  if (nums.length !== 4) return "";
  return (
    '<div class="flow">' +
    ["原始问答", "精确去重后", "近似去重后", "最终保留"]
      .map((s, i) => "<div><small>" + s + "</small><b>" + nums[i] + "</b></div>")
      .join("") +
    "</div>"
  );
}
function srcRows(rows) {
  return rows
    .map(({ id, score }, i) => {
      const d = byId.get(id);
      return (
        '<button class="src" data-doc="' +
        esc(id) +
        '"><span class="order">' +
        num(i + 1) +
        "</span><span><b>" +
        esc(d.title) +
        "</b><small>" +
        esc(filename(d)) +
        " · " +
        (offline ? "BM25 " : "重排 ") +
        score.toFixed(offline ? 2 : 3) +
        '</small></span><span data-icon="next">' +
        icon("next", 16) +
        "</span></button>"
      );
    })
    .join("");
}
let last = null,
  copyText = "",
  serial = 0;
function render(q, result) {
  const { rows, ms, refused, answer } = result;
  const top = byId.get(rows[0]?.id);
  const text = refused
    ? result.missing
      ? "候选资料未能支持你要核对的“" +
        result.missing +
        "”。请查看来源，避免用相关数字代替所问指标。"
      : "现有证据不足以回答这个问题。请核对候选资料，或改问数据来源、清洗规则和评分方法。"
    : answer || top.text;
  const title = refused ? "没有找到足够依据" : answer ? "基于检索资料的回答" : top.title;
  const body = answer
    ? esc(text).replace(/\[(\d+)\]/g, (s, n) =>
        rows[n - 1]
          ? '<button class="cite" data-doc="' + esc(rows[n - 1].id) + '">' + s + "</button>"
          : s,
      )
    : esc(text).replace(/\d[\d,]*(?:\.\d+)?%?/g, (x) => "<strong>" + x + "</strong>");
  const badge = refused ? "暂不作答" : answer ? "DeepSeek" : "证据摘录";
  copyText =
    q +
    "\n" +
    text +
    (refused
      ? ""
      : "\n" +
        rows
          .slice(0, answer ? rows.length : 1)
          .map((r, i) => "[" + (i + 1) + "] " + byId.get(r.id).url)
          .join("\n"));
  last = { q, ...result };
  const info = offline ? "中文双字组 BM25" : "BGE + BM25 → RRF → 重排";
  const exampleIndex = bundle.report?.rows.findIndex((r) => r.question === q) ?? -1;
  const comparison =
    exampleIndex >= 0
      ? '<button class="review" data-review="' + exampleIndex + '">对照模型实测</button>'
      : "";
  const links =
    !refused && !answer
      ? '<button class="proof" data-doc="' +
        esc(top.id) +
        '">' +
        icon("papers", 16) +
        " " +
        esc(filename(top)) +
        " · 第 " +
        esc(lineNo(top)) +
        " 行 " +
        icon("next", 13) +
        "</button>"
      : "";
  $("#answerArea").innerHTML =
    '<article class="panel answer"><div class="head"><div class="cap">' +
    icon("answer", 21) +
    ' 问答结果 <span class="' +
    (refused ? "fail" : "tag") +
    '">' +
    badge +
    '</span></div><button id="copy" class="copy">' +
    icon("copy", 15) +
    " 复制</button></div>" +
    '<div class="grow"><h2>' +
    esc(title) +
    "</h2><p>" +
    body +
    (!refused && !answer
      ? '<button class="cite" data-doc="' + esc(top.id) + '">[1]</button>'
      : "") +
    "</p>" +
    (!refused && !answer ? flow(top) : "") +
    links +
    "</div>" +
    '<div class="summary">' +
    icon("clock", 15) +
    " " +
    (ms < 0.1 ? "&lt;0.1" : ms.toFixed(1)) +
    " ms <b>·</b> " +
    info +
    comparison +
    "<button data-trace>检索详情 ↗</button></div></article>" +
    '<aside class="panel evidence"><div class="head"><div class="cap">' +
    icon("papers", 22) +
    ' 候选证据 <span class="num">' +
    rows.length +
    '</span></div><span class="hint">按相关性排序</span></div>' +
    (rows.length
      ? srcRows(rows.slice(0, 3))
      : '<p class="note" style="margin:24px 0">没有匹配的片段。</p>') +
    (rows.length > 3
      ? '<button class="plain wide" data-more>查看全部 ' +
        rows.length +
        " 条候选 " +
        icon("arrow", 15) +
        "</button>"
      : '<button class="plain wide" data-view="library">浏览证据库 ' +
        icon("arrow", 15) +
        "</button>") +
    "</aside>";
}
async function ask(q) {
  q = q.trim();
  if (!q) {
    $("#query").focus();
    return;
  }
  const n = ++serial;
  $("#query").value = q;
  $("#clear").hidden = false;
  if (offline) {
    render(q, runSearch(q));
    return;
  }
  $("#answerArea").innerHTML = '<div class="panel full">正在本机检索与重排…</div>';
  $(".submit").disabled = true;
  try {
    const res = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ q }),
    });
    const result = await res.json();
    if (!res.ok) {
      if (serial === n) {
        $("#answerArea").innerHTML = '<div class="panel full" role="alert"></div>';
        $("#answerArea .panel").textContent = result.error || "请求未完成，请稍后重试。";
      }
      return;
    }
    if (serial === n) render(q, result);
  } catch (e) {
    if (serial === n)
      $("#answerArea").innerHTML =
        '<div class="panel full">查询失败。请检查本机服务或模型配置，重新提交。</div>';
  } finally {
    if (serial === n) $(".submit").disabled = false;
  }
}
$("#search").onsubmit = (e) => {
  e.preventDefault();
  ask($("#query").value);
};
$("#query").oninput = () => ($("#clear").hidden = !$("#query").value);
$("#clear").onclick = () => {
  $("#query").value = "";
  $("#clear").hidden = true;
  $("#query").focus();
};
function library(category = "全部") {
  const cats = ["全部", ...new Set(docs.map((d) => d.category))];
  $("#sourceMeta").textContent =
    docs.length + " 条整理笔记 · " + countFiles + " 份公开文件 · 点击卡片核对源码或报告";
  $("#filters").innerHTML = cats
    .map(
      (x) =>
        '<button class="' +
        (x === category ? "on" : "") +
        '" data-category="' +
        esc(x) +
        '">' +
        esc(x) +
        "</button>",
    )
    .join("");
  const q = $("#libQuery").value.trim().toLowerCase();
  const subset = docs.filter(
    (d) =>
      (category === "全部" || category === d.category) &&
      [d.text, d.title, filename(d)].join(" ").toLowerCase().includes(q),
  );
  $("#catalog").innerHTML =
    subset
      .map(
        (d) =>
          '<button class="record" data-doc="' +
          esc(d.id) +
          '"><span class="line"><span class="tag">' +
          esc(d.category) +
          "</span>" +
          icon("next", 15) +
          "</span><h3>" +
          esc(d.title) +
          "</h3><p>" +
          esc(d.text) +
          '</p><span class="code">' +
          esc(filename(d)) +
          " · L" +
          esc(lineNo(d)) +
          "</span></button>",
      )
      .join("") || '<p class="note">没有匹配的证据，请更换筛选条件。</p>';
}
$("#libQuery").oninput = () => library($("#filters .on")?.dataset.category);
function bench() {
  if (!report) {
    $("#benchMeta").textContent =
      "运行 python demo/lab.py eval 和 python demo/pack.py 后可查看结果。";
    $("#export").hidden = true;
    return;
  }
  const { answerable: n, n: total, modes, summary, rows, threshold, p50, p95 } = report;
  for (const b of document.querySelectorAll("[data-suite]")) {
    const suite = b.dataset.suite;
    b.classList.toggle("on", bundle[suite] === report);
    b.setAttribute("aria-pressed", String(bundle[suite] === report));
    b.textContent = (suite === "challenge" ? "挑战集" : "开发集") + " · " + bundle[suite].n + " 题";
  }
  $("#benchMeta").textContent =
    "Python 实测快照 · " +
    n +
    " 道有答案题 + " +
    (total - n) +
    " 道无答案题 · 点击题目对照每一路的结果";
  const rate = (a, b) => ((100 * a) / b).toFixed(1) + "%";
  $("#benchContent").innerHTML =
    '<div class="results"><article class="board"><h2>证据检索对照</h2><div class="scroll"><table><thead><tr><th>检索方法</th><th>Hit@1</th><th>Hit@5</th><th>MRR@5</th></tr></thead><tbody>' +
    modes
      .map((m, i) => {
        const s = summary[m];
        return (
          "<tr><td>" +
          ["BM25", "BGE 向量", "RRF 融合", "融合 + 重排"][i] +
          '</td><td><div class="scorebar"><span><b style="width:' +
          rate(s.hit1, n) +
          '"></b></span>' +
          rate(s.hit1, n) +
          "</div></td><td>" +
          rate(s.hit5, n) +
          "</td><td>" +
          s.mrr5.toFixed(3) +
          "</td></tr>"
        );
      })
      .join("") +
    '</tbody></table></div><p class="note">按标注的证据 ID 判定命中，统计拒答前的排名。MRR@5 是首个命中名次倒数的平均值，前五未命中记 0。</p></article>' +
    '<article class="board"><div class="line"><h2>拒答阈值实验</h2><button class="question reset" id="reset">恢复默认</button></div>' +
    '<div class="line cutoff"><input type="range" min="0" max="1" step="0.01" value="' +
    threshold +
    '" id="limit" aria-label="模拟拒答阈值"><output id="cut" for="limit"></output></div>' +
    '<p class="note">仅模拟首条重排分低于阈值时的拒答，不含问答页的指标检查。拖动不会改变原始结果。</p>' +
    '<div class="stat"><div><strong id="reject"></strong><small>无答案题正确拒答</small></div><div><strong id="miss"></strong><small>有答案题被误拒</small></div></div>' +
    '<div class="stat"><div><strong>' +
    p50 +
    " ms</strong><small>检索与重排 P50</small></div><div><strong>" +
    p95 +
    " ms</strong><small>检索与重排 P95</small></div></div></article></div>" +
    depthChart() +
    '<div class="actions groups">' +
    ["全部问题", "重排未排第一", "无答案题", "拒答错误"]
      .map(
        (s, i) =>
          '<button data-group="' + i + '" class="' + (!i ? "on" : "") + '">' + s + "</button>",
      )
      .join("") +
    "</div>" +
    '<div class="board"><div class="scroll"><table><thead><tr><th>问题</th><th>BM25</th><th>BGE</th><th>融合</th><th>重排</th><th>首条分数</th><th>阈值判定</th></tr></thead><tbody id="tests"></tbody></table></div>' +
    '<p class="note">数字表示首个预期证据的名次。横线表示前五未命中或题目没有标准证据。测试题由语料构造，未做独立盲测。预热后每题测一次，不含生成。此页展示本地 Python 测试记录，首页按当前运行模式实时检索。</p></div>';
  $("#limit").oninput = () => group(Number($(".groups .on")?.dataset.group || 0));
  $("#reset").onclick = () => {
    $("#limit").value = threshold;
    $("#limit").oninput();
  };
  group(0);
}
function depthChart() {
  const budget = report === bundle.report ? bundle.depth : bundle.challengeDepth;
  if (!budget) return "";
  const rows = Object.entries(budget)
    .map(
      ([k, x]) =>
        "<tr><td>" +
        Number(k) +
        " 条</td><td>" +
        x.hit1 +
        " / " +
        x.answerable +
        "</td><td>" +
        x.hit5 +
        " / " +
        x.answerable +
        "</td><td>" +
        x.p50 +
        " ms</td><td>" +
        x.p95 +
        " ms</td></tr>",
    )
    .join("");
  return (
    '<details class="board budgets"><summary>重排要看多少条候选？<span>5 / 10 / 20 条实测</span></summary><div class="scroll"><table><thead><tr><th>候选数</th><th>首位命中</th><th>前五命中</th><th>P50</th><th>P95</th></tr></thead><tbody>' +
    rows +
    '</tbody></table></div><p class="note">独立计时实验。每题轮换三档顺序，计入混合检索和重排，不含生成。每档每题仅测一次。</p></details>'
  );
}
function group(i) {
  const cutoff = Number($("#limit").value);
  const rejects = (r) => r.bestScore === null || r.bestScore < cutoff;
  $("#cut").textContent = cutoff.toFixed(2);
  $("#reject").textContent =
    report.rows.filter((r) => !r.expected.length && rejects(r)).length +
    " / " +
    (report.n - report.answerable);
  $("#miss").textContent =
    report.rows.filter((r) => r.expected.length && rejects(r)).length + " / " + report.answerable;
  document
    .querySelectorAll("[data-group]")
    .forEach((b) => b.classList.toggle("on", Number(b.dataset.group) === i));
  $("#tests").innerHTML =
    report.rows
      .map((r, j) => {
        const normal = !!r.expected.length,
          good = rejects(r) !== normal;
        if (
          (i === 1 && (!normal || r.ranks.Rerank === 1)) ||
          (i === 2 && normal) ||
          (i === 3 && good)
        )
          return "";
        return (
          '<tr><td><button class="question" data-case="' +
          j +
          '">' +
          esc(r.question) +
          "</button></td>" +
          report.modes.map((m) => "<td>" + (r.ranks[m] || "—") + "</td>").join("") +
          "<td>" +
          (r.bestScore?.toFixed(3) ?? "—") +
          '</td><td><span class="' +
          (good ? "valid" : "fail") +
          '">' +
          (rejects(r) ? (normal ? "误拒" : "拒答") : normal ? "放行" : "未拒答") +
          "</span></td></tr>"
        );
      })
      .join("") || '<tr><td colspan="7">当前筛选无结果。</td></tr>';
}
function caseDetail(i, selected = report) {
  const r = selected.rows[i];
  dialog(
    "实测记录 · " + r.type,
    "<h2>" +
      esc(r.question) +
      "</h2><p>预期证据　" +
      (r.expected.map((id) => esc(byId.get(id).title)).join(" 或 ") || "无") +
      "</p>" +
      (r.reason ? '<p class="note">标注说明　' + esc(r.reason) + "</p>" : "") +
      '<p class="note">暖机后检索与重排用时 ' +
      r.ms +
      " ms，未调用生成模型。展开结果可查看每条候选。</p><hr>" +
      selected.modes
        .map(
          (m) =>
            "<details" +
            (m === "Rerank" ? " open" : "") +
            '><summary style="cursor:pointer;padding:7px 0">' +
            m +
            "　" +
            (r.ranks[m]
              ? "第 " + r.ranks[m] + " 名"
              : r.expected.length
                ? "未命中"
                : "无标准答案") +
            "</summary><ol>" +
            r.top[m]
              .map(
                (id) =>
                  '<li><button class="question" data-doc="' +
                  esc(id) +
                  '">' +
                  esc(byId.get(id).title) +
                  "</button></li>",
              )
              .join("") +
            "</ol></details>",
        )
        .join("") +
      '<button class="plain wide" data-source="' +
      (selected === bundle.report ? "report" : "challenge") +
      '" data-try="' +
      i +
      '">带入问答页 ' +
      icon("arrow", 16) +
      "</button>",
  );
}
$("#export").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
  );
  a.download = report === bundle.report ? "retrieval-dev.json" : "retrieval-challenge.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
};
document.addEventListener("click", async (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const d = b.dataset;
  if (d.view) show(d.view);
  if (d.doc) evidence(byId.get(d.doc));
  if (d.category) library(d.category);
  if (d.suite) {
    report = bundle[d.suite];
    bench();
  }
  if (d.review !== undefined) caseDetail(+d.review, bundle.report);
  if (d.group !== undefined) group(+d.group);
  if (d.case !== undefined) caseDetail(+d.case);
  if (d.try !== undefined) {
    $("#detail").close();
    show("ask");
    const q = bundle[d.source].rows[+d.try].question;
    if (mode === "generate") {
      $("#query").value = q;
      $("#clear").hidden = false;
      $("#query").focus();
    } else ask(q);
  }
  if (d.example !== undefined) {
    if (mode === "generate") {
      $("#query").value = examples[+d.example][1];
      $("#clear").hidden = false;
      $("#query").focus();
    } else ask(examples[+d.example][1]);
  }
  if ("more" in d) dialog("候选证据", "<h2>" + esc(last.q) + "</h2>" + srcRows(last.rows));
  if ("trace" in d) {
    const matched = last.rows[0]?.matched;
    dialog(
      "检索详情",
      "<h2>" +
        esc(last.q) +
        "</h2><p>" +
        (offline
          ? "本页用相邻汉字组成的词项及英文、数字实时计算 BM25，标题权重加倍。按匹配覆盖度、得分和数量单位做启发式拒答。仅展示首条笔记的原文摘录。"
          : "在本机取词法与向量两路候选，按 RRF 融合，交叉编码器最多重排 " +
            Number(last.candidate_limit) +
            " 条。最高分低于设定阈值时不作答。") +
        "</p>" +
        (matched?.length
          ? '<p class="note">首条匹配词　' + esc(matched.join(" · ")) + "</p>"
          : "") +
        (!offline && Number.isFinite(last.queue_ms)
          ? '<p class="note">队列 ' +
            last.queue_ms +
            " ms · 检索 " +
            last.retrieval_ms +
            " ms · 生成与核验 " +
            last.generation_ms +
            " ms</p>"
          : "") +
        '<p class="note">分数用于排序和筛选，不能当作正确率。' +
        (offline ? "时间只计算浏览器内的检索和判定。" : "时间按服务端用时统计。") +
        "</p><hr>" +
        srcRows(last.rows),
    );
  }
  if (b.id === "copy") {
    try {
      await navigator.clipboard.writeText(copyText);
      b.textContent = "已复制";
      setTimeout(() => (b.innerHTML = icon("copy", 15) + " 复制"), 1600);
    } catch {
      dialog("复制回答", '<p style="white-space:pre-line">' + esc(copyText) + "</p>");
    }
  }
});
library();
bench();
show(location.hash.slice(1), false);
if (mode === "generate") {
  $("#query").value = examples[0][1];
  $("#answerArea").innerHTML =
    '<div class="panel full">选择示例后点击检索，才会向模型服务提交请求。</div>';
} else ask(examples[0][1]);
