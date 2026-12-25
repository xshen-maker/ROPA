# Validation record: 2026-12-25 paper-suite audit v3

Executed locally, offline, using Python 3.10 / PyTorch 2.6.0 / Transformers
4.44.2 in the existing test environment:

```bash
python -m unittest discover -s tests -v
python -m compileall -q ropa tests
bash -n scripts/paper/run_all.sh
```

The full unit suite passed **43 tests** (68.883 seconds). Coverage includes:

- Exact target-parameter counts for Qwen2 and TinyLlama at 2× and 3.5×,
  independently checked against meta-device model construction.
- Toy GQA models from both families: construction, save/reload, streamed
  attention and module outputs, matched-input controls, 2× and 3.5× expansion.
- A tied-embedding Qwen2 source evaluated repeatedly without GPU residency
  assumptions; saved whitebox artifacts and checksum-based reuse.
- CPU continuous training versus checkpoint-resumed training, with identical
  final weights and loss sequence; checkpoint-retention rules.
- Synthetic tests of time-accounting replay, sustained threshold crossing,
  full ten-task reporting, incomplete-result rejection and data fingerprints.
- Synthetic figure/table generation, including training insets, attention
  heatmaps, module bars, layer curves, and radius/locality/window plots.
- Real data preparation code with small local fixtures: token budgets, EOS,
  normalization, partial-file detection, and preventing accidental overwrite.
- The 10K/30K continuation and 30K/50K scratch schedules; shared 50K-step
  token stream with validated token counts; 6K/10K/18K/30K Harness milestones
  and retention of the corresponding scratch checkpoints.
- Pinned official-checkpoint download orchestration (mock network), separate
  official initialization paths and explicit tokenizer selection; both source
  types saved and reported independently. No official weights were downloaded.
- Long-budget figure/table rendering with synthetic scores, including the
  18K/30K main table and separate matched-budget 6K/10K CSV. The focused
  paper-suite tests were rerun after the final compact table-format change.
- Audit-v3 contracts reject missing or duplicate radius/locality points,
  inconsistent recovered-optimum counts, missing training fields and incorrect
  token totals. Changed diagnostic protocols are rejected before solving.
- Actual CPU training/resume fixtures also check the explicit loop clock and
  data cursor. Rendering checks include source-training CSVs and focused
  motivation plots; packaging checks include file checksums and exclusions of
  weights and token binaries.

The per-figure/table capture map and scope limitations are documented in
[`PAPER_DATA_COVERAGE.md`](PAPER_DATA_COVERAGE.md). Audit-v3 does not change
the budget-v2 training or evaluation milestones.

Synthetic test results are temporary fixtures and are not experiment evidence.
No real model training, C4 download, full Harness evaluation, or four-A100
benchmark was launched. The clean-environment network installation and actual
four-GPU memory/throughput remain to be verified on the remote server. The
one-click launcher first tests the largest target for 100 steps before
continuing the fixed full schedule.

This update also corrected the matched-input hook to accept attention inputs
passed as keyword arguments, and the Harness comparison to ignore only the
validated checkpoint-specific metadata rather than treating checkpoint paths
as changes in task definitions.
