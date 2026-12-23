const $ = (id) => document.getElementById(id);
const node = (tag, text, cls) => {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};
let result;
function probabilities(names, values) {
  const group = node("div");
  names.forEach((name, index) => {
    const row = node("div", undefined, "probability"),
      track = node("div", undefined, "track"),
      fill = node("i");
    fill.style.width = (values[index] * 100).toFixed(1) + "%";
    track.append(fill);
    row.append(
      node("span", name),
      track,
      node("b", (values[index] * 100).toFixed(1) + "%"),
    );
    group.append(row);
  });
  return group;
}
function tokenRow(title, values, className = "") {
  const wrapper = node("div"),
    row = node("div", undefined, "token-row");
  wrapper.append(node("span", title, "small-label"));
  values.forEach((value) =>
    row.append(node("span", value, "token " + className)),
  );
  wrapper.append(row);
  return wrapper;
}
function drawLoss(values) {
  const max = Math.max(...values, 0.001);
  $("loss").replaceChildren(
    ...values.map((loss, index) => {
      const bar = node("div", undefined, "loss-bar");
      bar.style.height = Math.max(3, (loss / max) * 100) + "%";
      bar.title = "轮次 " + (index + 1) + "：" + loss.toFixed(4);
      return bar;
    }),
  );
  $("loss-label").textContent =
    "第 1 轮 " +
    values[0].toFixed(4) +
    " → 第 " +
    values.length +
    " 轮 " +
    values.at(-1).toFixed(4);
}
function heatmap(rows, signed = false) {
  const grid = node("div", undefined, "heatmap");
  grid.style.gridTemplateColumns =
    "repeat(" + rows[0].length + ",minmax(32px,1fr))";
  rows.forEach((row) =>
    row.forEach((value) => {
      const cell = node("span", value.toFixed(2), "cell");
      const amount = Math.min(1, Math.abs(value));
      cell.style.background = signed
        ? value < 0
          ? "rgba(197,91,76," + (0.1 + amount * 0.8) + ")"
          : "rgba(45,132,121," + (0.1 + amount * 0.8) + ")"
        : "rgba(91,103,191," + (0.08 + amount * 0.85) + ")";
      cell.style.color = amount > 0.65 ? "white" : "#26354e";
      cell.title = String(value);
      grid.append(cell);
    }),
  );
  return grid;
}
function render() {
  const sample = result.examples[Number($("sample").value || 0)];
  const box = $("example");
  box.replaceChildren();
  renderSample(sample, box);
}
async function main() {
  try {
    const response = await fetch("./results.json");
    if (!response.ok) throw new Error("未找到训练结果");
    result = await response.json();
    $("train").textContent = result.train_samples.toLocaleString();
    $("test").textContent = result.test_samples.toLocaleString();
    $("parameters").textContent = result.parameters.toLocaleString();
    $("accuracy").textContent = (result.accuracy * 100).toFixed(1) + "%";
    result.examples.forEach((_, index) => {
      const option = node("option", "测试样本 " + (index + 1));
      option.value = index;
      $("sample").append(option);
    });
    drawLoss(result.loss);
    $("sample").addEventListener("change", render);
    render();
    $("loading").hidden = true;
    $("results").hidden = false;
  } catch (error) {
    $("loading").textContent = "无法读取训练结果：" + error.message;
    $("loading").classList.add("error");
  }
}
function renderSample(sample, box) {
  box.append(
    tokenRow("输入序列", sample.tokens),
    tokenRow("真实下一步", sample.target),
    tokenRow(
      "模型预测（首步仅供观察，指标从第二步开始计算）",
      sample.prediction,
    ),
    node(
      "p",
      "隐状态矩阵（行：时间步，列：隐状态单元）。红色为负值，绿色为正值。",
    ),
    heatmap(sample.hidden, true),
    node("p", "最后一步的概率"),
    probabilities(["符号 0", "符号 1", "符号 2"], sample.probabilities.at(-1)),
  );
}
main();
