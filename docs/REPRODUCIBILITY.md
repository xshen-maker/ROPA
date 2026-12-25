# Reproducibility

The new four-setting protocol is specified in `configs/paper_suite.json` and
`configs/llama11b.json`. The latter is a shared template; the suite overrides
the target head dimension, DP settings, continuation budgets and milestones. See `scripts/paper/README.md` for
the complete training/evaluation/timing definitions.

The suite records immutable configuration, package versions, source hashes,
model/dataset revisions, packed-token hashes, hardware UUIDs, per-attempt logs,
checkpoint identities, and Harness document/prompt hashes. Resume rejects
incompatible inputs. Result collection excludes model/token binaries but
retains their manifests and all numerical summaries used for figures/tables.

Source training is shared between the two expansion ratios within a model
family. The 2x setting uses 20K source + 10K continuation versus 30K scratch;
3.5x uses 20K + 30K versus 50K scratch. Both share the same 50K-step token
stream, with 2x reading a prefix. Harness exports 6K/10K for both, plus
18K/30K for 3.5x; matched scratch checkpoints add the 20K source budget.
Main tables compare 60%/100% milestones and label actual steps. Cross-ratio
final scores have different budgets; the matched-budget CSV retains 6K/10K.
LR schedules are defined over each full run, not held identical across ratios.
Do not compare a
different source checkpoint, tokenize with a different model, or merge old
heuristic ROFT runs into this local-DP experiment.

Official pretrained checkpoints are pinned to the config/tokenizer revision
and used only for the primary whitebox report. A second whitebox branch uses
the trained 20K source. Their weights, constructions, requests and outputs are
separate; official construction time is not part of training time-to-loss.

The comparison uses one training seed. Per-task standard errors and paired
example outcomes support further analysis but do not replace multi-seed runs.
The final report is generated only after completeness checks pass; incomplete
archives are explicitly labeled and missing results are never estimated.
