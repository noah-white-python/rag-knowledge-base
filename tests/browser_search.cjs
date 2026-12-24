const assert = require("node:assert/strict");
const search = require("../demo/search.js")(require("../demo/records.json"));
for (const [question, id] of [
  ["近似去重多删了多少条？", "filter-funnel"],
  ["综合分和复杂度都用 4 分作门槛，有什么区别？", "two-thresholds"],
  ["合成的 998 条算进 19,332 条了吗？", "synthetic-results"],
  ["测试集默认留多少条？", "publish-split"],
]) {
  const result = search(question);
  assert(!result.refused);
  assert.equal(result.rows[0].id, id);
}
for (const q of ["", "人工复核的准确率是多少？", "明天北京的天气怎么样？"]) {
  assert(search(q).refused);
}
console.log("Browser search smoke tests passed");
