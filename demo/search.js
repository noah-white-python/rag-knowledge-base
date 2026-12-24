/* Browser-only baseline. No access to expected labels, cached results or network. */
function makeSearch(records, measures = []) {
  const rules = measures.map((r) => ({
    metric: r.metric,
    question: new RegExp(r.pattern, "i"),
    support: new RegExp(r.evidence, "i"),
  }));
  function terms(s) {
    const norm = s
      .normalize("NFKC")
      .toLowerCase()
      .replace(/数据集|这批数据/g, " ")
      .replace(/(\d),(?=\d{3})/g, "$1")
      .replace(/打分/g, "评分")
      .replace(/回复|回答/g, "答案")
      .replace(/剔除|移除|删掉|删了|去掉/g, "删除")
      .replace(/剩下|留下|留存/g, "保留")
      .replace(/几条|多少条/g, " 条 ")
      .replace(/每一批/g, "每批")
      .replace(/抽取|抽出/g, "抽")
      .replace(/([a-z_]+)-([a-z_]+)/g, "$1-$2 $1 $2")
      .replace(
        /多少|哪些|怎么|如何|是不是|是否|什么|请问|能否|可以|一个|几个|为什么|有没有|默认的/g,
        " ",
      )
      .replace(/[的了吗呢呀啊还都和与是把为会有]/g, " ");
    const out = [];
    for (const m of norm.matchAll(/[a-z_][a-z_\d-]*|\d+(?:\.\d+)?|[\u3400-\u9fff]+/gu)) {
      const w = m[0];
      if (/^[a-z_\d]/.test(w)) out.push(w);
      else {
        for (let i = 0; i < w.length - 1; i++) out.push(w.slice(i, i + 2));
        if (w.length === 1 && "字条分".includes(w)) out.push(w);
      }
    }
    return out;
  }
  const df = new Map();
  const index = records.map((doc) => {
    const words = terms(doc.title + " " + doc.title + " " + doc.text);
    const tf = new Map();
    words.forEach((w) => tf.set(w, (tf.get(w) || 0) + 1));
    tf.forEach((_, w) => df.set(w, (df.get(w) || 0) + 1));
    return { id: doc.id, tf, n: words.length };
  });
  const avg = index.reduce((n, d) => n + d.n, 0) / index.length;
  const idf = (w) =>
    Math.log(1 + (index.length - (df.get(w) || 0) + 0.5) / ((df.get(w) || 0) + 0.5));
  return (query) => {
    const t = performance.now(),
      q = [...new Set(terms(query))];
    const known = q.filter((w) => df.has(w));
    const rows = index
      .map(({ id, tf, n }) => {
        const matched = known.filter((w) => tf.has(w));
        const score = matched.reduce((s, w) => {
          const freq = tf.get(w);
          return s + (idf(w) * freq * 2.5) / (freq + 1.5 * (0.25 + (0.75 * n) / avg));
        }, 0);
        return { id, score, matched };
      })
      .filter((r) => r.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 5);
    const best = rows[0];
    const coverage = best ? best.matched.length / Math.max(known.length, 1) : 0;
    // Require lexical evidence, including coverage of query terms absent from this corpus.
    const doc = records.find((d) => d.id === best?.id);
    const quantitative =
      /多少钱|多少条|条数|几条|多少对|几名|占几成|准确率|花[了费]|几次|占比/.test(query);
    const missingUnit =
      quantitative &&
      (!/[\d一二三四五六七八九十百]/.test(doc?.text || "") ||
        (/花[了费]|人民币|费用|多少钱/.test(query) && !/[元￥$]/.test(doc?.text || "")));
    const missing = rules.find(
      (r) => r.question.test(query) && !r.support.test(doc?.text || ""),
    )?.metric;
    const refused =
      !best ||
      !!missing ||
      missingUnit ||
      best.score < 2.6 ||
      coverage < 0.3 ||
      best.matched.length / Math.max(q.length, 1) < 0.15 ||
      (best.matched.length < 2 && q.length > 3);
    return { rows, refused, missing, ms: performance.now() - t };
  };
}
if (typeof module !== "undefined") module.exports = makeSearch;
