const assert = require("node:assert/strict");
const { inspect, clean, sample } = require("../demo/audit.js");

const example = inspect(sample);
assert.deepEqual(example.stats, {
  total: 12,
  malformed: 0,
  missing: 1,
  duplicates: 1,
  quality: 3,
  kept: 7,
});
assert.deepEqual(
  example.issues.map((r) => r.line),
  [3, 5, 7, 8, 9],
);
assert.equal(example.issues[0].firstLine, 1);
assert.equal(clean(" \n\t全角　　ＡＢＣ\u0000  \t ？\r\n"), "全角 ABC ?");
assert.equal(clean(123), "");

const qa = (question, answer) => JSON.stringify({ question, answer });
const alpaca = (instruction, output) =>
  JSON.stringify({ instruction, output, input: "private context" });
const secret = "<img src=x onerror=alert(1)>";
const edge = inspect(
  "\uFEFF" +
    [
      qa("问题五字符", "一二三四五12345"),
      alpaca("问题五字符", "一二三四五１２３４５"),
      qa("问题五字符", "字".repeat(2000)),
      qa("问题五字符", "字".repeat(2001)),
      qa("问题五字符", "一二三四123456"),
      qa("四字符😀", "一二三四五六七八九十"),
      qa("五个字符😀", "一二三四五六七八九十"),
      qa(123, secret),
      qa("测试敏感信息", secret),
      "not JSON",
      "[]",
      "null",
      "",
      JSON.stringify({ instruction: "missing" }),
      qa("问题五字符", "字".repeat(2001)),
      qa("甲乙丙丁戊", "一二三四五六七八九十"),
      qa("甲乙丙丁戊一", "二三四五六七八九十"),
    ].join("\r\n") +
    "\n",
);
assert.deepEqual(edge.stats, {
  total: 17,
  malformed: 4,
  missing: 2,
  duplicates: 2,
  quality: 5,
  kept: 4,
});
assert.equal(edge.issues.find((i) => i.line === 15).firstLine, 4);
assert.equal(edge.issues.find((i) => i.line === 17).stage, "quality");
assert.equal(edge.issues.find((i) => i.line === 13).stage, "malformed");
assert(!JSON.stringify(edge).includes(secret));
assert(!JSON.stringify(edge).includes("private context"));
assert(!JSON.stringify(edge).includes("问题五字符"));
assert.throws(() => inspect("  \n\n"), /没有/);
assert.throws(() => inspect("{}\n".repeat(50001)), /50,000/);
console.log("JSONL audit tests passed");
