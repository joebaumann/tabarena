# TabArena parity results

The [Harbor adapter](https://github.com/harbor-index/adapters/pull/9) and its [original-side wrapper](https://github.com/joebaumann/tabarena/tree/154760f69bda306c9ffa807f8ab66b721171dcc0/harbor_parity) used `claude-code@2.1.333` with `claude-haiku-5-5` through the Amazon Bedrock profile `us.anthropic.claude-haiku-5-5`. Both sides ran the same 12 of 51 TabArena-Lite tasks nine times.

| Metric | Original (mean ± sample SEM) | Harbor (mean ± sample SEM) |
|---|---|---|
| Mean reference-relative reward ↑ | 0.9627 ± 0.0037 | 0.9636 ± 0.0039 |
| Mean improvability (%) ↓ | 3.7298 ± 0.3679 | 3.6397 ± 0.3884 |

Rewards use the original native errors. For a scored submission with error `e` and best published fold-0 default error `b` among the eight reference methods, reward is 1 for `e ≤ b` and `b / e` otherwise. The run score averages task rewards. All 216 submissions scored without imputation.

- `original_parity/runN.json` and `harbor_parity/runN.json` contain the unchanged trial records.
- `results_collection/` contains the per-run results and the full-precision arrays in `parity_summary.json`. Run the adapter's `scripts/parity_aggregate.py` on the two sets of run files to reproduce the table.
- `config.yaml` contains the Harbor parity configuration.

## Oracle and invalid submission

On 2026-12-16, Harbor 0.28.0 with Modal 1.6.4 ran all 51 TabArena-Lite tasks with the updated verifier in a separate environment. All 51 earned reward 1.0 and matched the native scorer's optimum, including the floating-point floor for log loss. Harbor reported no exceptions.

- [Oracle summary](oracle/result.json) lists the task digests, native errors and rewards. Each `oracle/<task-id>/` contains the verifier's original `reward.txt` and `result.json`. [Harbor job](oracle/job.json) · [Terminal output](oracle/console.txt)
- [Invalid submission](controls/rmse_overflow/summary.json) ran separately. To reproduce it, copy `tabarena-v01-363612-r0-f0` (airfoil_self_noise), replace only `solution/predict.py` with [this predictor](controls/rmse_overflow/predict.py), and run the oracle on that copy. The finite predictions of `1e200` overflow RMSE. The verifier reported [invalid_submission](controls/rmse_overflow/result.json) and wrote [0.0](controls/rmse_overflow/reward.txt). [Harbor counted the zero](controls/rmse_overflow/job.json) with no exception.

The [previous oracle summary](https://huggingface.co/datasets/joebaumann/tabarena-parity-experiments/blob/f2a3d11cb4c9275d01c8af6142902a60e0e9161a/adapters/tabarena/oracle/result.json) remains available. The 216 parity trial records and aggregate statistics are unchanged.
