## 安装

在本项目目录中执行，需要 uv、Git、可访问 SDK Git 仓库的网络，以及放大器和显卡驱动。

```powershell
uv sync --locked --python 3.12.13
uv run --locked python -m unittest test_online_experiment -v
uv run --locked python .\verify_online_runs.py
```

使用 pyproject.toml 和 uv.lock 管理依赖，SDK 固定到已测试的 Git 提交。不要复制旧 .venv，也不要用另一个 requirements.txt 覆盖环境。完整流程验证使用合成信号，不打开硬件，结果位于 online_results/software_checks。

## 运行

先将目标显示器设为 Windows 主显示器，并在系统中选择相应刷新率。

```powershell
# 600 Hz，M4；一次训练，三种算法随机顺序各测一段
uv run --locked python .\online_experiment.py --config .\online_config_600hz.json --task-m 4
# 120 Hz，M4；每段测试完成 30 个完整提示
uv run --locked python .\online_experiment.py --config .\online_config.json --task-m 4 --online-stop-mode segments --online-cue-count 30
```

放大器预热且有新鲜数据后显示第一次 `PRESS SPACE TO START`；按 SPACE 开始训练。训练结束黑屏拟合并冻结三种模型，解码追上实时数据后显示第一段测试的提示。三段测试各自等待新的 SPACE，从初始相位启动刺激，缓冲结束后计分。段间黑屏。ESC 退出并保存。

600 Hz 配置仅改变刷新率，FS=2000、窗口200样本、刺激10 Hz和训练时长保持一致。实际600 Hz帧间隔及硬件采集仍需在目标电脑上验证。

无放大器、无窗口的短流程：

```powershell
uv run --locked python .\online_experiment.py --simulate --headless --training-blocks 1 --train-cue-seconds 1 1 --skip-seconds 0.2 --min-samples 5 --online-seconds 2
```

## 文件与 Git


- online_core.py：滤波、取窗、模型和时间准确率。
- SSVEP_stimulator.py、util.py：刺激界面及共享状态。刺激模块仍导入 SSVEP_decoder.py 和 SSVEP_recorder.py，因此随项目保留。
- usb_acquisition_benchmark.py：采集连接辅助函数，也是可单独使用的空采工具。
- switch_event/label_switch_accuracy_analysis_1.py：离线算法参考快照，仅一致性测试读取；不是运行实验所需的数据集。
- source_manifest.json：迁移时原始代码 SHA256，记录初始来源，后续改动不要求与其相同。
- online_experiment_README.md：完整范式、参数和输出说明。

原始数据、模型、虚拟环境和测试输出由 .gitignore 排除。保留源码、配置、测试、uv.lock 和文档。实际运行参数另外保存于每次结果的 config.json。


## 刺激停顿定位

默认开启主线程分段计时、垃圾回收和窗口状态记录。使用说明、输出文件及开销测试见 [timing_diagnostics_README.md](timing_diagnostics_README.md)。通过 --no-timing-diagnostics 可关闭新增定位记录。

## 已录制在线数据验证

使用同频相位编码专用脚本验证一次 `online_experiment.py` 实验：

```powershell
uv run --locked python .\validate_online_run.py .\online_results\YOUR_RUN
uv run --locked python -m unittest test_validate_online_run -v
```

输入目录应保留 `config.json`、`summary.json`、`recording.npz`、`training.json`、
`frozen_model.joblib`、`events.json`、`predictions.json`、`decoder_batches.csv` 和
`batches.csv`。模型文件只加载自己的实验输出，joblib 使用 Python 对象反序列化。
脚本适配 M2/M4 三模型冻结的当前在线格式；旧单模型 MAT 回放不在此入口的范围内。

验证按记录检查、窗口重建、解码重放、拟合审核、计分重算、切换分析执行：

1. 检查 EEG/States/metadata 长度、采样率、有效性、标签和亮度对应关系、采集异常，
   并用显示帧及固定相位差独立计算亮度，核对同频方波。
2. 按 `edge × 注视类别` 重建训练窗口，逐条比较训练索引、类别计数、有效阶段、
   提示段和训练跳过时间。窗口不能包含测试样本。
3. 用 `(stimulus_id, edge_sample, edge)` 匹配在线事件，用对应 edge 的冻结模型重放，
   核对窗口、分数、预测类别和方法。每个边沿都比较全部类别；相同采样点的不同
   边沿保留为不同事件。移除测试提示标签后，事件分组和 EEG 特征应保持一致。
4. 独立计算 TRCA/eTRCA 模板平均与矩阵，检验空间权重对应最大广义特征值；
   逐组重新拟合两层 LDA 并比较参数。LDA 使用完整降采样窗口，默认特征率 1000 Hz。
   另用显式线性判别/相关系数核对打分，用整段因果滤波检查各 edge 的首个训练和
   测试窗口，核对连续滤波状态及降采样对齐。
5. 检查发布时间、测试边界、过期状态和标签范围，独立积分“保持的输出是否等于
   当前提示”，比较全程准确率。若原 summary 含切换后排除 600 ms 的指标，也进行
   比较；旧 summary 缺少该指标时另行计算并给出提示，不判为计算错误。
6. 分测试输出切换锁定准确率曲线、持续正确恢复时间、未恢复事件和时间混淆表。
   无提示数据仍检查计算一致性，准确率保持为空。

结果默认写入 `YOUR_RUN/validation_online/`：

| 文件 | 内容 |
|---|---|
| `validation_report.json` / `.txt` | 各项通过、失败、未检查及原因；软件版本和配置 |
| `training_counts.csv` | edge（1 起始）× 类别的有效训练数 |
| `prediction_replay.csv` | 每条记录的原预测、重放预测和最大分数差异 |
| `metrics.json` | 独立计算的准确率及恢复统计 |
| `switch_curve.csv` | 各时间偏移的准确率与有效切换数 |
| `switch_events.csv` | 每次切换、观察时长、恢复起点及确认时间 |
| `confusion_seconds.csv` | 各提示/输出组合持续秒数，输出 0 包括首次预测前的时间 |

默认曲线范围为切换前 0.3 秒至后 2 秒、步长 25 ms；按相邻切换和测试边界截断，
各偏移保留有效事件数。恢复为首次连续正确 200 ms 的区间起点，确认时间晚 200 ms。
未恢复事件保留，恢复时间中位数只使用已恢复事件。曲线为 CSV 数据，不作平滑或插值。

```powershell
uv run --locked python .\validate_online_run.py .\online_results\YOUR_RUN --before 0.3 --after 2 --step 0.025 --hold-seconds 0.2
uv run --locked python .\validate_online_run.py .\online_results\YOUR_RUN --skip-refit --output .\online_results\YOUR_RUN\validation_quick
```

退出码 0 表示检查通过（可能有提示），1 表示失败，2 表示验证不完整。
`--skip-refit` 跳过耗时的拟合核验，结果标为不完整。模拟数据和中断实验会注明。
计分以解码器实际发布时间为准，区别于后续反馈显示帧和物理发光时间。
验证通过表明记录与计算一致；模型泛化和真人效果仍由独立测试数据评价。
拟合核验保留当前 LDA 的训练集内两层 stacking 规则；重放不复现当时的进程调度。
