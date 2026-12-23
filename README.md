# RNN 序列预测实验室 · RNN Sequence Lab

[![CI](https://github.com/ZJarrive/rnn-sequence-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ZJarrive/rnn-sequence-lab/actions/workflows/ci.yml) · [版本记录 / Releases](https://github.com/ZJarrive/rnn-sequence-lab/releases) · [反馈 / Issues](https://github.com/ZJarrive/rnn-sequence-lab/issues/new/choose)

[在线演示 · Live demo](https://zjarrive.github.io/rnn-sequence-lab/) · [训练代码 · Source](train.py) · [示例数据 · Results](results.json) · [贡献指南 · Contributing](CONTRIBUTING.md)

训练一个简单循环网络预测下一个数字，观察它如何利用前两个数字判断循环方向，并在更长的测试序列上继续预测。

Train a small recurrent model to predict the next symbol and inspect how it follows a cycle beyond the training horizon.

## 从一个样本开始 / Explore a sample

选择一个以 0 开头的样本。观察第二位数字是 1 还是 2，判断它沿哪个方向循环。对照每个时间步的隐状态行和预测，再查看最后一步的三类概率。

Choose a sequence beginning with 0 and check whether the next symbol is 1 or 2. Compare the hidden-state rows with the predictions and inspect the final probability distribution.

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

三个起点和两个方向只产生六种循环模式。测试衡量同一规则下的长度外推，不能据此推断任意序列或自然语言上的表现。

Three starts and two directions yield only six patterns. The score measures extrapolation to longer sequences under this fixed rule. It does not establish general sequence or language modeling performance.

## 论文参考 / Reference

[Elman (1990), Finding Structure in Time](https://www.sciencedirect.com/science/article/pii/036402139090002E)
