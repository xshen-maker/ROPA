# 论文图表与数据捕获核对清单（audit-v3）

核对对象：当前 `ROFT论文.txt` 的图表及新一轮 Qwen2 / TinyLlama、2× / 3.5× 协议。
这不是正式实验已完成的证明；只有实际运行后的 `COMPLETENESS.json` 为 true，才可用结果填表。
本次不修改论文。原论文仍有 1.5×、旧 batch、旧机器和旧数字，不能原样套用到新结果。

## 逐项对应

路径中的 `<setting>` 是 `qwen2_integer`、`qwen2_noninteger`、`tinyllama_integer` 或
`tinyllama_noninteger`；`<stage>` 是 `cloning` / `zero_padding` / `ropa` / `target`。

| 论文项目 | 必须保留的数据 | 对应输出与检查 |
|---|---|---|
| Fig.1 方法概览、Fig.3 架构、Fig.4 分组示意、Fig.7 权重构造 | 示意图本身不依赖训练日志；实际构造分组/复系数见 `initializations/<stage>/expansion.json` | 不自动重画示意图；ROPA 的 solution 保留 groups、owner、coefficients、DP 代价与计数 |
| Fig.2 hidden-state error | 白盒 `length-1024/modules.json` 的逐序列 layer_output | `report/figures/*_motivation_challenge.pdf/png`，与 Fig.12 同源数据，不是另一次实验 |
| Fig.5 短窗口拟合 | `diagnostics/short_window_<base>.json`：L、alpha、group、原始残差、范数、拟合系数 | 两个 base 各 9 个 L × 2 个 alpha，共 18 点；缺点或重复点不通过 |
| Fig.6 局部性 | `diagnostics/locality_<base>.json`：每个独立 group、距离、大小、连续性、alpha、残差和系数 | 核对全部预定义采样组 × 两种 alpha；报告聚合不能代替原始组记录 |
| Fig.8 / Fig.9 training dynamics | `<setting>/<stage>/attempts/*/train.jsonl`：每 optimizer step 的 raw loss、EMA、LR、梯度范数、tokens、时间、显存 | 检查有效 step 从 1 到最终步连续、EMA 跨恢复一致、token 数符合 batch × length；完整曲线 CSV，图内放大后 40% 区间 |
| 源模型训练与时长 | `<family>_integer/source/attempts/*`，其他设置只链接同一 source | 新增 `report/*_source_training.csv`、`*_source_validation.csv`；源模型不因复用而漏包 |
| Table II time-to-loss | `hardware.json`、`command.json`、`console.log`、`command-timing.json`、每步 elapsed、checkpoint-events、construction-complete | 源训练、构造和目标训练分开记录；CPU 构造不乘 GPU 数；raw/EMA 都保留；CSV 记录阈值、命中 step 和预算；失败重跑时间不抹除 |
| Table III 十任务宏平均 | 每个 Harness job 的 `results.json`、`request.json`、完整任务配置/版本、`paired-samples.json.gz` | 10 个任务齐全、完整 split、metric 不替换；主表 60%/100% 预算，另保留 6K/10K matched-budget CSV |
| 附录逐任务表 | 上述 Harness 的未取整分数、task SE、样本量、逐样本正误与样本/提示 hash | 所有评估 checkpoint 的逐任务表；跨倍率也核对同一家族的样本/提示指纹；不伪造训练 seed 方差 |
| Fig.10 Qwen2 heatmap、附录 TinyLlama heatmap | 白盒 `heads.json`：sequence、layer、head、mean TV、max-query TV、evaluation | 每序列每层每头都须有 end-to-end / matched-input 两条；核对均值、最大 cell 与 summary 一致 |
| Fig.11 module bars | `modules.json`：每序列每层 Norm1/Attention/Norm2/FFN 的 relative L2，两种 evaluation | 每序列先跨层平均，再算 8 序列均值与 min/max；保留未截断值，不用显示下限覆盖真实零值 |
| Fig.12 layer curves | `modules.json` 中 residual 后的 layer_output | 可计算逐层序列均值、min/max 阴影、最后一层误差与跨层均值 |
| Table IV step-0 loss、8-token prefix 对照 | `length-8/` 和 `length-1024/` 的 losses.json、tokens.json | 每条序列源/目标 loss 和 delta，8 条各自记录；同一批 token 在两种倍率、两类 source 中保持一致 |
| Fig.13 radius trade-off | `radius_small.json`，`small/` 和 `exact/` 原始解 | 22 个实例 × 6 个半径 × 3 次重复 = 396 条；保存 objective、raw residual、搜索时间、transitions，核对恢复计数；红线对数轴 |
| 正文真实规模 DP 分析 | `radius_full.json` 和 `full/` 原始解 | 32→112、两个 base × 4 个安全半径 × 3 次 = 24 条；不可行须记录原因，不作为缺失或伪造成功；有可行解则检查全部 112 个频率覆盖及系数 |
| 符号表、理论上界 | 不依赖训练数据 | 不作为日志采集项目 |

## 白盒数据来源与训练数据不得混用

- `whitebox_official/<stage>/`：官方预训练源；主 `report/` 中的白盒图表。
- `whitebox/<stage>/`：本次 20K 源；`report_trained_source/` 中的补充白盒图表。
- 每套都保留 request、source/target 权重 hash、token hash、FP32/eager 协议、硬件及完成文件校验。
- 训练/Harness 使用本次训练的源及目标，绝不借用官方预训练源的训练收益。

## 时间口径及不能混淆的日志

新主表采用完整训练命令 wall time，含模型加载、已经发生的 eval/save、失败重跑，
并单列 CPU 构造；这与旧论文的“训练循环内 elapsed”不是同一口径。
v3 额外记录 `loop-start.json`、每步 `loop_elapsed_seconds`、累计 evaluation/checkpoint 时间及
attempt summary 的 loop elapsed，便于分别审核加载和循环时间。`active_seconds`、累计计时器
恢复自 checkpoint，不包含被回滚的无效更新；完整 invocation 计时保留这些实际成本。
不能把两种计时直接混合。新表生成后，论文实验设置须按实际选择的时间口径更新。

train.jsonl 从第一次更新（step 1）开始；step-0 是独立 validation / 白盒 loss，
不是同一个 minibatch 的 training loss，不能拼接后冒充同一指标。最大模型 pilot 的 100 步
属于正式 Target-Scratch 的前 100 步，不额外重启一次或重置学习率。

## 真正不在本次采集范围内的内容

1. 不保存所有 token×token attention matrices 或完整 hidden-state tensors。
   当前热力图、柱状图、折线及误差条只需逐序列统计，均已保存。
   若以后改画原始 attention probability 散点/矩阵，需保留权重后重跑 forward。
2. 当前正文异常 head 的“Q/K content 放大特定频率相位误差”属于额外因果诊断，
   不能从 TV/relative L2 推出。本脚本不提供逐频率消融，旧解释不能直接沿用到新 3.5× 实验。
3. 官方源此前预训练的 GPU-hours 不可从本次日志恢复，不计入本次训练对比。
4. 单训练 seed；task SE、8 序列的 min/max 都不是多训练 seed 的方差。

## 交付与故障处理

最终 `paper-results-*.tar.gz` 包含原始数值日志、逐样本正误、构造元数据和绘图数据。
`RESULTS_INDEX.json` 列出打包文件的长度和 SHA256，便于接收后验证传输完整性。
模型/optimizer、token 二进制、缓存和 symlink 不打包；实际 source 日志在 integer 目录中。
服务器上的完整实验目录应保留到审阅结束，不能因为已发回小结果包就删除权重。

checkpoint 提交前同步 train/validation 日志到磁盘。普通失败/中断有命令计时及独立 attempt；
突然断电/SIGKILL 仍可能缺总时长或留下不完整最后一行。检查器会报错，不能保证任意硬件故障
下零丢失，也不会自动估计缺失时间。离线测试通过不等于四卡正式流程已经跑通。
