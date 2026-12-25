# 四种扩展设置：正式论文实验一键运行

当前为 **audit-v3**：训练预算保持 budget-v2 不变，新增日志/数学实验完整性检查与结果包校验清单。
逐张图、逐张表的数据来源见 [论文数据覆盖清单](../../docs/PAPER_DATA_COVERAGE.md)。

这不是 demo。脚本会下载真实 C4、训练模型、运行完整 Harness 和初始化诊断，最后生成图、表和结果包。**会占用四张 GPU 很长时间。** 不需要先手工创建 Python 环境，但服务器必须已有 Conda、Git、能访问 PyTorch/Hugging Face/GitHub 的网络，以及支持 CUDA 12.4 的驱动。

## 1. 本次到底跑什么

倍率指每个 Q/K head 的维度，不是模型总参数倍率。层数、query head 数和 KV head 数保持不变，hidden width 和 FFN width 同步扩展。

| 源模型 | 设置 | Q/K head dimension | 目标参数量 | 对照方法 |
|---|---|---|---|---|
| Qwen2-0.5B | Integer, 2× | 64 → 128 | 1,975,987,968（约 1.98B） | Cloning / ROPA / Target-Scratch |
| Qwen2-0.5B | Non-integer, 3.5× | 64 → 224 | 5,336,568,384（约 5.34B） | Zero-Padding / ROPA / Target-Scratch |
| TinyLlama-1.1B | Integer, 2× | 64 → 128 | 4,137,865,216（约 4.14B） | Cloning / ROPA / Target-Scratch |
| TinyLlama-1.1B | Non-integer, 3.5× | 64 → 224 | 12,327,906,304（约 12.33B） | Zero-Padding / ROPA / Target-Scratch |

**总计 14 次训练，不是四次训练**：两个源模型各从头训练一次，再对四种设置分别跑基线、ROPA、Target-Scratch。两种倍率复用同一源模型与同一 tokenizer 的数据文件。所有 GPU 训练串行执行，每次使用全部四张卡，不会同时启动多个四卡任务。

训练比较中的源权重来自本次 **20K 步从头训练**，不使用官方预训练权重作为训练起点。另下载相同版本的官方预训练权重，**仅用于独立白盒诊断**；两种源模型的诊断分别保存，不能混写。

### 训练预算和超参数

- Source-Scratch：20K optimizer steps，学习率 `3e-4`。
- 2×：Cloning / ROPA 各继续训练 **10K** steps；Target-Scratch **30K** steps。
- 3.5×：Zero-Padding / ROPA 各继续训练 **30K** steps；Target-Scratch **50K** steps。
- continuation 学习率 `2e-5`；Target-Scratch 学习率 `1e-4`。
- 序列长度 1024，每卡 micro-batch 1，梯度累积 8，4 卡全局 batch 32；每步输入 32,768 tokens。
- AdamW：betas `(0.9, 0.95)`、epsilon `1e-8`、weight decay `0.1`、gradient clipping `1.0`。
- 前 2% steps warmup，随后 cosine decay 至峰值学习率的 10%。
- BF16 参数、梯度和 Adam 动量，FSDP FULL_SHARD、activation checkpointing、SDPA；没有 FP32 master weights，不采用 CPU optimizer offload。
- 单训练 seed `1234`，数据 seed `2026`。这些是预先固定的实验设置，不表示已调得最优，也不构成多 seed 统计验证。
- ROPA：`L=8`；2× 用 `alpha=0,r=1`，3.5× 用 `alpha=1e-3,r=2`。

配置入口为 `configs/paper_suite.json`，基础训练参数在 `configs/llama11b.json`。后者名字保留自旧协议，suite 覆盖 head dimension、各倍率的继续训练步数和评估节点，并自动计算 scratch 步数与共享数据预算。**本次不要运行旧的 `scripts/experiments/` 或 `scripts/demo/`。**

同一家族的 3.5× 目标约为 2× 目标参数量的 2.7–3.0 倍，因此本轮将继续训练预算增加为三倍。这是可配置的研究预算，不是已验证的最优数据量，也不意味着 12.33B 已经充分预训练。同一设置内的方法保持相同数据、步数与超参数；**不同倍率的最终结果不能当成相同 token 预算的对比**。

### C4 数据量

每个 tokenizer 准备 **1,638,400,000 train tokens + 524,288 validation tokens**。同一家族的两种倍率和三种方法共享这些 token IDs，不重复下载四套数据。两个 tokenizer 编码不同，不能共享同一个 token 二进制文件；合计约 **3.28B train tokens**，uint32 训练数据约 **12.21 GiB**，另需 validation 和网络缓存空间。这里是编码后 token 数，不是 C4 压缩文件大小或不重复文档数。

Source 使用前 20K 步的数据。2× continuation 使用第 20K–30K 步的数据；3.5× 使用第 20K–50K 步的数据。两者前 10K continuation 的 token IDs 相同，后者随后读取新增数据，不循环小语料。Target-Scratch 分别读取前 30K / 完整 50K 步的数据，同一设置内与 source + continuation 的总 token 预算相等。

| 阶段 | 步数 | 输入 tokens（每模型家族） |
|---|---:|---:|
| Source-Scratch（共享） | 20K | 655,360,000 |
| 2× continuation（每方法） | 10K | 327,680,000 |
| 2× Target-Scratch | 30K | 983,040,000 |
| 3.5× continuation（每方法） | 30K | 983,040,000 |
| 3.5× Target-Scratch | 50K | 1,638,400,000 |

14 次训练合计 **360K optimizer steps / 11.80B 输入 tokens**，不等于下载了 11.80B 个不重复 token。学习率衰减按每次完整训练长度计算；即便 6K/10K checkpoint 的已见 token 数相同，两种倍率的完整学习率计划也不同，不能视为只改变模型大小的消融。

使用 C4 `en` 的 train/validation 两个 split，流式缓冲打乱、拼接文档、追加 EOS；保存版本 SHA、tokenizer 哈希、token 文件哈希及实际 token 数。不是人工文本，也不是把少量数据反复重复至目标步数。最后一个文档可以按预算截断。

## 2. 开始前确认机器

需要同一台机器上的 **4×A100，单卡至少 40GB**。脚本检查 GPU 空闲状态，不会杀掉别人进程。

- 输出磁盘首次检查至少 **1800 GiB 可用**；另留 Hugging Face 缓存空间。增加的长训练 checkpoint、官方源诊断构造权重、optimizer 及安全写盘临时副本都会占空间。这是保守门槛，不是实测峰值。
- 最大模型阶段至少 **128 GiB 可用 CPU RAM**，建议机器配备 256GB 或更多。这里是可用内存，不是机器标称总内存。
- 不要求预装系统 CUDA toolkit；需要驱动能运行 CUDA 12.4 PyTorch wheel。
- 尚未在这台远程四卡机器实测显存峰值或吞吐量，不能保证任何 40GB 拓扑都能直接跑通。入口会先运行最大 Target-Scratch 的 100-step pilot；成功后从同一优化器状态继续，**不重置学习率计划**。若 OOM 或初始化失败就停止，请回传日志，不要自行降低某一组的 batch 或改精度后继续拼接结果。

先看硬件：

```bash
nvidia-smi
free -h
df -h
conda --version
git --version
```

## 3. 一条命令启动全部实验

把本更新包中的 `ropa/`、`scripts/`、`configs/`、`tests/`、requirements 和文档放到 GitHub **仓库根目录**，保持目录关系。入口应为 `scripts/paper/run_all.sh`。服务器 clone / pull 完整仓库后进入仓库根目录。

建议先开 tmux：

```bash
tmux new -s ropa-paper
```

然后执行（把 `/data/ropa-paper-results` 换成有足够空间的实际目录）：

```bash
ACKNOWLEDGE_PADDING=1 ALLOW_DATASET_CODE=1 \
GPUS=0,1,2,3 EXPERIMENT_ROOT=/data/ropa-paper-audit-v3 \
bash scripts/paper/run_all.sh
```

脚本自动创建 `ropa-paper` Conda 环境，安装固定版本依赖、安装本仓库、运行离线自测，然后按顺序完成数据、训练、白盒、Harness、数学诊断、图表和打包。若服务器已经有同名但不是本脚本创建的环境，脚本不会覆盖，改用 `ENV_NAME=ropa-paper-v2`。

- `ACKNOWLEDGE_PADDING=1`：确认已知限制。3.5× 两组都沿用相同非 Q/K padding；新增全零 FFN 单元可能保持零梯度。它们比较的是 **Q/K 初始化**，不能据此宣称新增容量全部可训练。见 `docs/KNOWN_ISSUES.md`。
- `ALLOW_DATASET_CODE=1`：允许固定版本 Harness 使用其任务所需的 legacy dataset loaders；仅从可信渠道获取依赖和数据。脚本不会请求 HF access token，也不会打包 token。
- Ctrl+B、再按 D：退出 tmux 界面但任务继续运行。
- `tmux attach -t ropa-paper`：回到任务界面。
- 可以设置 `HF_HOME=/data/hf-cache` 把缓存放到大磁盘；恢复时使用相同设置。

配置环境的第一步需要网络。脚本不会自动安装 Conda、GPU 驱动或 tmux；没有这些工具时请让管理员配置。

**新版启动时使用新的结果目录**。旧版两种倍率都是 10K continuation，不能在旧输出目录里直接改成 30K 后拼接，脚本会拒绝协议不一致的恢复。当前默认目录名含 `audit-v3`。如果 v2 已经在跑，不要热更新它的代码或删除结果，应先保留原环境和日志，由实验负责人评估如何追加检查。

## 4. 如何看进度、如何恢复

每个阶段会打印 loss、step、显存峰值和训练速度。最大模型 100-step pilot 的 summary 有粗略训练 ETA，**不包括其余 13 次训练、数据处理、评估和 checkpoint 开销**，不要把它直接当完整借卡时间。

中断后重新执行第 3 节同一条命令：已完成阶段跳过，未完成训练从最新完整 optimizer checkpoint 恢复，已完成白盒/Harness 结果经过哈希检查后复用。首次 pilot 会保留可恢复 checkpoint；随后每 2K steps 保存，训练完成保留最终结果。

限制：

- 运行开始后，不更新代码/依赖、不改配置、不切换 GPU 数或 GPU 顺序、不移动目录；它们都有一致性检查。
- 若训练在第一个 checkpoint 前失败、准备数据中断留下 partial、或扩展导出未完成，脚本会停止而不是擅自删除数据。保存报错日志后联系实验负责人处理。
- 若服务器断电/进程被强制 SIGKILL，可能缺失该次 invocation 的总时长。完整性检查会要求人工核实计时，不能静默填成零。
- 如果要更改协议，使用新的 `EXPERIMENT_ROOT`；不要覆盖旧结果。

也可在保持同样环境变量的情况下单独执行：

```bash
bash scripts/paper/run_all.sh plan         # 只保存计划，不训练/下载数据
bash scripts/paper/run_all.sh prepare      # 配置与真实 C4
bash scripts/paper/run_all.sh train        # 训练全部 14 组
bash scripts/paper/run_all.sh whitebox     # 初始化诊断
bash scripts/paper/run_all.sh harness      # 完整十任务，需要 ALLOW_DATASET_CODE=1
bash scripts/paper/run_all.sh diagnostics  # CPU 上的拟合、局部性、半径实验
bash scripts/paper/run_all.sh report       # 检查完整性、生成图表、打包
bash scripts/paper/run_all.sh collect      # 也能打包不完整的结果，明确标记 INCOMPLETE
```

上述命令都需使用同一个 `EXPERIMENT_ROOT`；单独 `train` 仍需 `ACKNOWLEDGE_PADDING=1`。`plan` 也会创建 Python 环境，不会启动 GPU 工作。

## 5. 具体保存什么，能对应哪些图表

| 论文内容 | 本次必须保留的原始数据 / 输出 |
|---|---|
| Fig.8/9 训练曲线 | 每步原始 loss、EMA、学习率、token 数、时间、显存；2× 显示前 10K、放大 6–10K；3.5× 显示前 30K、放大 18–30K；完整 30K / 50K scratch CSV 均保留 |
| Table II 时间 | 每次 invocation 的开始/结束和 elapsed、每步 elapsed、源训练、CPU 扩展构造时间、eval/save 时间、GPU UUID/拓扑、失败与重跑成本；分别输出 wall-hours 和 GPU-hours |
| Table III / 附录全任务 | 2× continuation 6K/10K，对应 scratch 26K/30K；3.5× continuation 6K/10K/18K/30K，对应 scratch 26K/30K/38K/50K；源 final；完整十任务分数、样本数、标准误、逐样本结果、任务配置、版本/哈希 |
| Attention heatmap | 初始化时每序列、每层、每 query head 的 TV、最大 query TV；end-to-end 与 matched-input 两种协议 |
| Norm1 / Attention / Norm2 / FFN | 每序列、每层、每模块的 relative L2，包含 matched-input 和 end-to-end；可以重算均值及 min/max 误差条 |
| Layer hidden states | 每序列每层 FFN residual 后的 relative L2；可以重画均值和阴影 |
| Step-0 loss | 同一批 8 条 validation 序列的完整 1024 长度与 8-token prefix、源/目标 loss、token IDs、模型哈希 |
| 拟合、局部性、半径图 | 原始分组、系数、残差、正则项、DP 计数；22 个小实例的 unrestricted reference；3 次单线程计时；32→112 的安全范围半径测试 |

白盒分析使用 **FP32、eager attention、逐层加载**，不等于训练采用 FP32。两套诊断均比较源与 step-0 expanded initialization，**不是 continuation 后 checkpoint**：

- `whitebox_official/`：官方预训练源，主报告 `report/` 的白盒图表采用这一套，与之前论文诊断设置保持一致。
- `whitebox/`：本次 20K 源模型，补充报告 `report_trained_source/`。训练曲线与时间、Harness 始终来自本次正式训练，两个报告里的这些结果相同，只有白盒部分不同。

两套使用同一批 validation token IDs、相同构造超参数；模型哈希、来源、结果目录分开记录。2× / 3.5× 都覆盖；不混入旧 1.5×。官方构造时间不计入本次训练的 time-to-loss。

Harness 十任务为 ARC-Easy、ARC-Challenge、HellaSwag、LAMBADA、PIQA、Winogrande、SciQ、LogiQA、LogiQA2、OpenBookQA。保存任务 metric 名，禁止 `acc` 与 `acc_norm` 静默替换。完整运行不使用 `limit`。共有 **40 个 evaluation jobs / 38 个唯一 checkpoint**；两个源模型各在两种设置中引用并分别评估。每个目录内已完成的 jobs 会复用。单 seed 的任务标准误不是训练 seed 方差，结果接近不能自动解释为统计等价。

主 Table III 展示每组 60% / 100% continuation 预算的结果，并标明实际步数：2× 是 6K/10K，3.5× 是 18K/30K。`table3_matched_budget.csv` 另列所有设置的 6K/10K，全部节点的逐任务 LaTeX 表均保留在报告目录。

每个源模型训练完成后先在 integer 目录运行完整十任务评估，提前暴露任务下载或运行问题；该目录后续会复用这次评估。noninteger 目录独立记录同一源 checkpoint 的评估，便于各设置独立审核。

### 时间口径（事先固定，不在看完结果后挑选）

时间阈值为对应基线最后一步的 **EMA training loss（beta=0.95）**。找最早达到该阈值且后续记录不再超过阈值的 step。没有达到则报告 `--`，不外推。原始 loss、验证 loss、EMA 全部保留，便于审阅。

- 扩展方法 wall time = 完整 source 训练命令 + CPU 构造 + target 命令运行至命中点；scratch 不加 source 时间。
- 命令时间包括加载、已经发生的验证/存盘和失败重跑；不包括两次命令之间停机等待，不包括 Harness、白盒和数据下载。
- GPU-hours 单列计算为四卡分配时间，不把 CPU-only 构造乘以 4。
- source 实际只训练一次/家族，但 Table II 对每种扩展方法计入同一份 source 成本；表中行成本不能直接相加作为整套实验实际用卡总量。
- 所有方法必须同一硬件运行；报告检查 UUID 和主机名。不再混用不同机器的时长。

### 数学实验范围

3.5× 对应 `F_S=32,F_T=112`。真实尺度只测试安全的半径 `.75,1,1.5,2`；`r=4` 的局部集合过大，不会盲目枚举。22 个小实例保留到 `r=4` 的三次计时及 exact-reference 比较；“exact”指完整候选空间的 DP，拟合仍采用数值计算，并对选中分组做 80-digit 复核。不要将有限实例的验证改写为真实尺度的全局最优保证。

## 6. 完成后交付哪个文件

最终应看到输出目录中的：

```text
suite-plan.json
COMPLETENESS.json                  # 必须 complete: true
RESULTS_INDEX.json                 # 结果包内文件的长度与 SHA256
qwen2_integer/                     # source 的实际拥有者
qwen2_noninteger/                  # source/data 对共享文件的链接
tinyllama_integer/                 # TinyLlama source 的实际拥有者
tinyllama_noninteger/
diagnostics/
official-models/                   # 固定 revision 的官方诊断源权重（不打包）
report/
  figures/*.pdf, *.png             # 单栏图；Attention/局部性按现有方案保留子图
  table2_*.tex, table2_training_cost.csv
  table3_main.tex, table3_macro.csv, table3_matched_budget.csv
  tasks_*.tex, task_scores_full.csv
  table4_*.tex, step0_losses.csv
  *_training.csv, *_validation.csv
  *_source_training.csv, *_source_validation.csv
report_trained_source/             # 20K 源模型的补充白盒图表
paper-results-时间戳.tar.gz         # 发回这个结果包
```

**把最新 `paper-results-*.tar.gz` 发给实验负责人**，不需要先传几百 GB 模型。包中有日志、数据清单、checkpoint 指纹、逐样本/逐层指标和生成的图表；不包含模型权重、optimizer、训练 token 二进制或缓存。请暂时保留服务器上的权重和完整结果目录，直到论文审阅确认完毕，方便额外诊断。

若 `COMPLETENESS.json` 为 false，结果包只能用于排查，不是可直接填表的最终结果。概念示意图（架构/权重构造图等）不依赖训练数据，本脚本不自动重画。

## 7. 已验证和未验证的边界

本地只运行小型离线 CPU 测试：参数计数、两类模型 2×/3.5× 构造、matched-input 诊断、checkpoint 断点续跑、结果文件/图表生成。正式模型与 C4 **未在本地下载和训练**。安装网络可用性、四卡 FSDP 显存峰值、实际耗时与新任务精度，必须由远程 pilot 和正式运行确认。本脚本不会声称提前知道 ROPA 更好，也不会补造缺失结果。
