# RNN 序列预测实验室 · RNN Sequence Lab

[![CI](https://github.com/ZJarrive/rnn-sequence-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ZJarrive/rnn-sequence-lab/actions/workflows/ci.yml) · [版本记录 / Releases](https://github.com/ZJarrive/rnn-sequence-lab/releases) · [反馈 / Issues](https://github.com/ZJarrive/rnn-sequence-lab/issues/new/choose)

[在线演示 · Live demo](https://zjarrive.github.io/rnn-sequence-lab/) · [训练代码 · Source](train.py) · [示例数据 · Results](results.json) · [贡献指南 · Contributing](CONTRIBUTING.md)

训练一个简单循环网络预测下一个数字，观察它如何利用前两个数字判断循环方向，并在更长的测试序列上继续预测。

Train a small recurrent model to predict the next symbol and inspect how it follows a cycle beyond the training horizon.

## 从一个样本开始 / Explore a sample

1. 在「观察时间步」选第 1 步。切换「起点 0」的正向和反向模式，查看三个符号的概率。两条序列的真实下一步不同，模型此时都只看到 0，因此预测相同。
2. 选第 2 步，再切换方向。正向序列以 0 → 1 开头，反向序列以 0 → 2 开头。对比高亮的隐状态行和下一符号概率，观察模型如何利用第二个输入。
3. 选第 12 步。训练时模型只处理过 8 步输入，此时还能预测正确吗？

Choose step 1 and switch between the two patterns starting at 0. The model sees the same prefix and produces identical probabilities even though the correct next symbols differ. At step 2, compare the highlighted hidden states for 0 → 1 and 0 → 2. Then inspect step 12, beyond the eight training steps.

## 本地运行 / Run locally

仅浏览演示时，在仓库根目录启动静态服务器，打开 [本地演示](http://127.0.0.1:8080/)。页面直接读取随仓库提供的 `results.json`。

To explore the bundled results, run this command in the repository root and open [the local demo](http://127.0.0.1:8080/).

```sh
python -m http.server 8080 --bind 127.0.0.1
```

## 训练与测试 / Train and test

已在 Python 3.11 和 CPU 版 PyTorch 上验证。激活虚拟环境后运行下列命令。样本由脚本本地生成。

Tested on Python 3.11 with CPU PyTorch. Activate a virtual environment and run these commands. The script generates data locally.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python train.py --epochs 2 --output experiment.json
```

运行 `python train.py` 会按默认轮数重新生成演示文件 `results.json`，刷新页面即可查看。模型初始化和批次打乱使用种子 42，训练集和测试集分别使用种子 1 和 2。不同环境下浮点结果可能有微小差异。

Run `python train.py` to replace `results.json` using the default epoch count, then refresh the page. Initialization and shuffling use seed 42. Training and evaluation data use seeds 1 and 2 respectively. Floating-point values may vary by environment.

### 浏览器测试 / Browser checks

使用 Node.js 24 和 Python 3 运行以下命令。Playwright 会启动临时服务器，逐一对照 6 种模式、12 个时间步的预测、概率和隐状态。训练和浏览演示均无需 Node.js。

Use Node.js 24 and Python 3 for these checks. Playwright starts a temporary server and compares the displayed values for all 72 combinations against `results.json`. Node.js is optional for training and viewing the demo.

```sh
npm ci
npx playwright install chromium
npm test
```

## 模型与结果 / Model and results

起点从 0、1、2 中随机选取，步长固定为 +1 或 −1，结果对 3 取模。每个输入数字使用三维独热编码。16 维 tanh 循环单元传递隐状态，线性层预测下一个数字，训练时使用梯度裁剪。输入序列训练时为 8 步，测试时为 12 步。

A sequence starts at a random symbol and advances by +1 or −1 modulo 3. A 16-unit tanh RNN processes one-hot symbols, followed by a three-class linear layer. Training uses gradient clipping. The training and evaluation inputs have 8 and 12 steps respectively.

| 指标 / Metric | 随仓库提供的训练结果 / Bundled run |
| --- | ---: |
| 训练样本 / Training examples | 900 |
| 测试样本 / Test examples | 180 |
| 参数量 / Parameters | 387 |
| 训练轮数 / Epochs | 10 |
| 第 2–12 步预测准确率 / next-symbol accuracy at steps 2–12 | 100.0% |

每个测试样本的 `hidden` 有 12 行、16 列。首步只看到一个数字，两个方向均有可能。训练损失和准确率都从第二步开始计算，每个测试序列有 11 次计分预测。演示保留首步预测，便于观察模型的初始判断。

Each `hidden` array has 12 rows and 16 columns. A single symbol leaves both directions possible. Loss and accuracy exclude the first prediction, yielding 11 scored positions per test sequence. The demo retains the initial prediction for inspection.

### 适用范围 / Scope

三个起点和两个方向只产生六种循环模式。页面从测试集中为每种模式选取一条样本，准确率仍按全部 180 条序列计算。测试衡量同一规则下的长度外推，不能据此推断任意序列或自然语言上的表现。

Three starts and two directions yield only six patterns. The demo displays one test sequence per pattern. Accuracy uses all 180 test sequences. The score measures extrapolation to longer sequences under this fixed rule. It does not establish general sequence or language modeling performance.

## 论文参考 / Reference

[Elman (1990), Finding Structure in Time](https://www.sciencedirect.com/science/article/pii/036402139090002E)
