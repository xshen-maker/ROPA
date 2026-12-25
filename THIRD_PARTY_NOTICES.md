# Third-party notices and source provenance

This directory was prepared from the authors' HyperCloning research workspace.
It does not claim that the authors originated all model-growth rules.

- The upstream HyperCloning project, associated with *Scaling Smart:
  Accelerating Large Language Model Pre-training with Small Model Initialization*,
  supplies the broader cloning framework and research-workspace lineage.
  Preserve `licenses/HyperCloning-LICENSE.txt` and
  `licenses/HyperCloning-ACKNOWLEDGEMENTS.txt`. Their terms apply to covered
  upstream material, not automatically to all new contributions.
- `ropa/solver.py` derives from `test_rank1/roft_local_frontier_solver.py`.
- `ropa/construction.py` extracts the audited static-construction functions
  from `test_rank1/qwen_local_dp_whitebox.py`. Qwen2/Llama rotary-module
  compatibility was added for the pinned Transformers version.
- `ropa/metrics.py` derives from `test_rank1/test_ropa_11b_preservation.py`,
  with integer-cloning comparisons and Qwen2 compatibility added.
- `ropa/train.py` is a portable, reduced training entry point following the
  optimizer/FSDP settings in `test_rank1/qwen_frequency_lift_ddp_train.py`.
  It is not a byte-for-byte copy of the historical trainer.
- Historical expansion scripts remain in the research workspace; they are not
  part of this standalone new-experiment package.
- PyTorch, Transformers, Accelerate, NumPy, mpmath, safetensors, SentencePiece,
  and LM Evaluation Harness are external dependencies, not vendored code.

Before public release, the authors must review the attribution, select a license
for their own contributions, and confirm permissions for all included files.
Do not infer a license or a verified bibliographic entry from this document.
