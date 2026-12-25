# ROPA 中文入口

本次正式实验（Qwen2-0.5B / TinyLlama-1.1B，各 2× / 3.5×）请按
[一键运行说明](scripts/paper/README.md) 操作，唯一入口为
`bash scripts/paper/run_all.sh`。环境变量、硬件要求和已知限制都在该说明中。

当前为 **budget-v2**：2× 继续训练 10K 步，3.5× 继续训练 30K 步；
Target-Scratch 分别为 30K / 50K 步。每家族共享一个 20K 源模型，
每个 tokenizer 准备约 16.38 亿训练 tokens。升级时请使用新的结果目录。
**audit-v3 更新**保持上述预算，补强日志和结果完整性检查；
详见[论文图表数据清单](docs/PAPER_DATA_COVERAGE.md)。不要在实验运行中更新代码。

- 小规模流程测试：`scripts/demo/README.md`，不是本次正式实验。
- 旧 TinyLlama→约11B 协议：`scripts/experiments/README.md`，不要与新 3.5× 配置混用。
- 低层扩展、训练、评估接口：[README.md](README.md)。
- [已知限制](docs/KNOWN_ISSUES.md)。

源码原创部分的发布许可证仍需作者确认，见 `LICENSE_STATUS.md`。
