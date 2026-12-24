const assert = require("node:assert/strict");
const search = require("../demo/search.js")(
  require("../demo/records.json"),
  require("../demo/measure_rules.json"),
);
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
assert.equal(search("清洗后答案长度的中位数是多少？").missing, "分位统计");
assert.equal(search("去年给模型打分实际花费多少元？").missing, "费用金额");
assert.equal(search("合成的 998 条里面劳动纠纷占多少条？").missing, "分组数量");
console.log("Browser search smoke tests passed");
