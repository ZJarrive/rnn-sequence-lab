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
function tokenRow(title, values) {
  const wrapper = node("div"),
    row = node("div", undefined, "token-row");
  wrapper.append(node("span", title, "small-label"));
  values.forEach((value) => row.append(node("span", value, "token")));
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
function heatmap(rows) {
  const grid = node("div", undefined, "heatmap");
  grid.setAttribute("role", "region");
  grid.setAttribute("aria-label", "隐状态矩阵，可横向滚动查看各单元");
  grid.tabIndex = 0;
  grid.style.gridTemplateColumns =
    "24px repeat(" + rows[0].length + ",minmax(34px,1fr))";
  rows.forEach((row, step) => {
    const line = node("div", undefined, "state-row");
    line.append(node("span", step + 1, "row-number"));
    row.forEach((value, unit) => {
      const cell = node("span", value.toFixed(2), "cell");
      const amount = Math.min(1, Math.abs(value));
      const color = value < 0 ? "172,64,49" : "24,110,100";
      cell.style.background =
        "rgba(" + color + "," + (0.08 + amount * 0.92) + ")";
      cell.style.color = amount > 0.78 ? "white" : "#101728";
      cell.title = `第 ${step + 1} 步 · 单元 ${unit + 1} · ${value}`;
      line.append(cell);
    });
    grid.append(line);
  });
  return grid;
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
    result.examples.forEach(({ tokens }, index) => {
      const [start, second] = tokens;
      const direction = (start + 1) % 3 === second ? "正向 +1" : "反向 −1";
      const option = node("option", `起点 ${start} · ${direction}`);
      option.value = index;
      $("sample").append(option);
    });
    for (let i = 1; i <= result.test_steps; i++) {
      const option = node("option", `第 ${i} 步`);
      option.value = i;
      $("step").append(option);
    }
    $("step").value = "2";
    drawLoss(result.loss);
    $("sample").addEventListener("change", renderSample);
    $("step").addEventListener("change", showStep);
    renderSample();
    $("loading").hidden = true;
    $("results").hidden = false;
  } catch (error) {
    $("loading").textContent = "无法读取训练结果：" + error.message;
    $("loading").classList.add("error");
  }
}
function currentSample() {
  return result.examples[Number($("sample").value)];
}
function renderSample() {
  const sample = currentSample();
  const details = node("div", undefined, "step-details");
  details.setAttribute("aria-live", "polite");
  details.id = "step-details";
  $("example").replaceChildren(
    tokenRow("输入序列", sample.tokens),
    tokenRow("真实下一步", sample.target),
    tokenRow("模型预测", sample.prediction),
    details,
    node(
      "p",
      "隐状态矩阵按时间步分行，每列代表一个隐状态单元。红色为负值，绿色为正值。",
    ),
    heatmap(sample.hidden),
  );
  showStep();
}
function showStep() {
  const sample = currentSample();
  const step = Number($("step").value);
  const index = step - 1;
  const prediction = sample.prediction[index];
  const target = sample.target[index];
  const scoring =
    index === 0
      ? "只有起点，方向未知，本步不计分"
      : prediction === target
        ? "预测正确"
        : "预测有误";
  document.querySelectorAll(".token-row, .heatmap").forEach((row) => {
    Array.from(row.children).forEach((item, i) => {
      item.classList.toggle("selected", i === index);
    });
  });
  $("step-details").replaceChildren(
    node("strong", `第 ${step} 步 · 下一符号概率`),
    node("p", `预测 ${prediction}，实际 ${target}。${scoring}。`),
    probabilities(["符号 0", "符号 1", "符号 2"], sample.probabilities[index]),
  );
}
main();
