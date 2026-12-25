# Known limitations relevant to the new paper suite

1. Pure zero-padding creates added FFN units whose gate/up/down weights are
   all zero. Their gradients can remain zero. Both 3.5× branches use the same
   non-Q/K rule; ROPA changes Q/K construction, not this trainability limitation.
   The launcher requires explicit acknowledgement and never silently changes
   only one branch to a different FFN initialization. Step-0 preservation alone
   does not demonstrate that added capacity is trainable.
2. Cloning is implemented for 2× head-dimension expansion. Non-integer 3.5×
   expansion uses padding for non-Q/K modules. Parameter ratios are not width
   ratios; the largest current target is approximately 12.33B, not 3.85B.
3. Local subset DP is exponential in candidate width. The safety limit is 16;
   it must not be bypassed just to run large-radius real-size experiments.
4. BF16 parameters and Adam moments save memory but are not FP32-master AdamW.
   All compared runs use the same documented precision policy. Four-A100
   memory/throughput must be checked on the actual machine; offline unit tests
   are not a large-model GPU validation.
5. One training seed and task-level standard errors do not establish statistical
   equivalence across training seeds. No automatic "within 0.5 pp = noise" rule
   is applied. Check individual tasks as well as the macro average.
6. Legacy results must not be relabeled as new local-DP results. The new suite
   saves code/config/data/checkpoint provenance and refuses incompatible resume.
7. The enlarged 3.5x continuation budget (30K versus 10K at 2x) is a research
   budget, not a compute-optimal or converged-pretraining claim. Compare methods
   within a setting. Final checkpoints across ratios have different token
   budgets; retained 6K/10K milestones permit additional matched-token analysis,
   but their full learning-rate schedules still differ.
8. Official-pretrained whitebox results and 20K-source whitebox results answer
   different questions and are never pooled. They measure TV and module/layer
   differences, not a causal per-frequency explanation for any anomalous head.

See `scripts/paper/README.md` for the complete protocol and recovery procedure.
