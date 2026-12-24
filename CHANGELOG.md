# 更新记录 / Changelog

## v0.2.0

- 演示覆盖全部 6 种不同的循环模式。切换方向时可保留时间步，对比同一起点下的预测。
- 可查看第 1 至 12 步的下一符号概率和对应隐状态。准确率仍按全部 180 条测试序列从第二步开始计算。
- 浏览器测试逐一核对 72 组页面读数和训练输出。
- Compare all six distinct cycles at any of the 12 steps. The demo highlights the matching hidden state and next-symbol probabilities. Browser tests check every combination against the training export.
- [在线演示 / Live demo](https://zjarrive.github.io/rnn-sequence-lab/)

## v0.1.0

- 演示页明确展示计分区间，首个符号不能确定序列方向，从第二步开始计算准确率。
- 改善小屏幕隐状态矩阵的可读性，增加序列、训练和导出检查。
- Clarify the first-step scoring exclusion and improve the hidden-state view on narrow screens.
- [在线演示 / Live demo](https://zjarrive.github.io/rnn-sequence-lab/)
