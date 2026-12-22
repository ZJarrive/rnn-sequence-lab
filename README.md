# RNN 序列预测实验室

[在线演示](https://zjarrive.github.io/rnn-sequence-lab/)

观察简单循环网络的隐状态如何积累前文信息并预测下一步符号。

## 论文与方案

参考 [Elman，Finding Structure in Time (1990)](https://www.sciencedirect.com/science/article/pii/036402139090002E)。本项目用 nn.RNN 实现 Elman 风格的 tanh 循环网络，时间步间共享权重，分类头预测下一符号。训练包含反向传播和梯度裁剪。

生成随机起点和方向的三符号循环序列，预测下一符号。训练输入 8 个时间步，测试输入 12 个时间步，检查网络在更长序列上的表现。第一个符号无法唯一确定方向，准确率从第二个时间步统计。

模型流程：序列单热编码 → tanh 循环单元 → 隐状态传递 → 线性分类 → 下一符号概率

## 安装与训练

```bash
python -m pip install -r requirements.txt
python train.py
```

脚本使用 CPU 和固定随机种子，按批训练、在独立测试集评估，并导出 results.json。结果包含损失、准确率、实际预测样本以及可视化数据。

## 网页演示

运行 `python -m http.server 8080`，访问 http://localhost:8080 。页面读取真实的训练输出，可以选择测试样本，查看结构、预测和损失。也支持 GitHub Pages。

本项目为论文核心结构的教学实现，实验数据和任务采用可复现的合成样例。


## 实测结果

合成独立测试集：180 个样本。准确率 100.0%。训练样本 900 个，共 10 轮；完整记录见 results.json。



