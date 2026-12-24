# 参与贡献 / Contributing

## 反馈问题 / Report a problem

请附上可复现步骤、Python 和 PyTorch 版本，或浏览器名称及视口宽度。涉及预测差异时，请注明输入序列、预测时间步、期望符号和实际符号。

Include reproduction steps, Python and PyTorch versions or browser and viewport size. For prediction issues include the input sequence, prediction step, expected symbol and actual symbol.

## 适合尝试的改进 / Where to start

可以添加不同序列长度下的误差曲线，或比较不同隐状态维度下的预测。修改预测逻辑时，用两个相同前缀、不同后缀的序列检查前缀预测是否一致，注明计分从哪一步开始。

Useful contributions include error curves over different sequence lengths and comparisons across hidden-state sizes. For model changes, compare identical prefixes with different suffixes and state which positions enter the metric.

## 验证改动 / Check your change

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python train.py --epochs 2 --output experiment.json
```

测试覆盖目标错位、未来输入对前缀预测的影响、首步计分规则和隐状态尺寸，也会实际训练两轮并验证导出的数据。实验期间请使用 `--output` 指定单独文件。如需更新公开样本，请按默认参数运行 `python train.py`，并在 PR 中记录环境、修改原因和指标变化。修改图表后请按 [README](README.md) 启动演示，切换样本并检查手机窄屏显示。

Tests cover target alignment, prefix causality, first-step exclusion and hidden-state dimensions. They also train for two epochs and validate the exported data. Use `--output` to keep experimental results separate. To update the published sample, run `python train.py` with defaults and describe the environment, rationale and metric changes in the pull request. For presentation changes, follow the [README](README.md) to serve the demo, switch samples and check a narrow viewport.

修改演示或导出格式后，请按 [README](README.md) 运行浏览器测试，确认切换循环方向时会保留时间步。新增展示字段时，请将页面值和训练结果的对比补充到 [steps.spec.js](tests/steps.spec.js)。

After changing the demo or export format, run the browser checks in the [README](README.md). Confirm that switching patterns preserves the selected step and extend [steps.spec.js](tests/steps.spec.js) to compare new fields with the exported values.

## 版本发布 / Releases

维护者在 [CHANGELOG.md](CHANGELOG.md) 中为新版本增加形如 `## v0.1.0` 的小节，并同步更新仓库中的版本号。主分支检查通过后，在对应提交上推送 `vX.Y.Z` 标签。GitHub Actions 会为标签重新测试，成功后将该小节作为 GitHub Release 说明。

Maintainers add a matching section to the changelog, update any package version, and tag the tested commit with `vX.Y.Z`. The tag workflow runs the tests again before publishing the release notes.
