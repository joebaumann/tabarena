# Harbor parity: original-side runner for TabArena

This directory adds what the [Harbor TabArena adapter](https://github.com/harbor-index/adapters/pull/9) needs for parity on the original benchmark side. TabArena has no LLM-agent harness, so this is Harbor's "Scenario 2": the same CLI agent the Harbor side runs is wrapped as an upstream TabArena system.

| Step | Implementation |
|---|---|
| Data and split | `tabarena.benchmark.task.openml.OpenMLTaskWrapper.from_task_id` and `get_split_indices(fold=0, repeat=0)` |
| Lifecycle | `tabarena.benchmark.exec_models.external.ExternalSystemModel.fit_custom` (native test shuffle and restore) |
| Fit | The agent (same version, model, instruction, image and limits as the Harbor task, read from its `task.toml`) runs in a Modal sandbox built from the task's environment image, launched with Harbor's agent and environment classes |
| Predict | The agent's frozen `predict.py` runs in a fresh no-network sandbox from the same image, with the Harbor verifier's limits (UID 10001, 180 s wall clock, 4 GiB) |
| Score | `tabarena.benchmark.experiment.experiment_runner.evaluate` with native labels and `LabelCleaner` |

The Harbor verifier is never used for scoring. Each trial also re-scores the native-order predictions with the adapter's verifier scorer and records the difference (`harbor_scorer_cross_check`). `native_parity.py check-data` verifies that the native split equals the generated Harbor task files value by value and in row order.

## Setup

The published runs used `154760f69bda306c9ffa807f8ab66b721171dcc0`. For new runs, use the revision linked in the adapter README, which leaves prediction setup failures unscored.

```bash
uv venv --python 3.12 .venv-parity
uv pip install --prerelease=allow --python .venv-parity/bin/python \
  'harbor[modal]==0.26.0' 'numpy==2.2.6' 'pandas==2.2.3' 'scikit-learn==1.7.2' \
  'autogluon.tabular==1.6.4b20261109' 'openml==0.15.1' 'psutil'
export PYTHONPATH="$PWD/packages/tabarena/src:$PWD/packages/bencheval/src"
export AWS_BEARER_TOKEN_BEDROCK=... AWS_REGION=us-east-1   # Claude on Amazon Bedrock; Modal credentials via `modal token set`
```

Generate the parity tasks with the adapter (`uv run tabarena --split parity --output-dir datasets/tabarena-parity` in `src/tabarena` of the adapters repository).

## Reproduce

```bash
# 1. Data equivalence (no model calls)
.venv-parity/bin/python harbor_parity/native_parity.py check-data \
  --task-dir <adapter>/datasets/tabarena-parity/tabarena-v01-* --output data_check.json

# 2. One original-side run (repeat with distinct run names through run9)
.venv-parity/bin/python harbor_parity/run_parity.py \
  --tasks-dir <adapter>/datasets/tabarena-parity --output-dir parity-runs/run1 --run-label run1
```

The Harbor side runs `harbor run -c tabarena_parity.yaml` from the adapter. The adapter's `scripts/parity_aggregate.py` applies the same reference-relative reward to both sides and averages over tasks. Invalid submissions receive zero reward. Only the secondary improvability statistic uses the default RandomForest error for invalid submissions.

If OpenML's split endpoint is unavailable, pass `--split-cache DIR` with copies of `splits_<task_id>.arff`. They are accepted only if their sha256 matches the hash recorded in the generated task's `tests/manifest.json`.

## Results

The [published results](results/README.md) include the original trial records for both sides, per-task [oracle](oracle.jpg) outputs and separate checks for float32 rounding and RMSE overflow. The original runner commit predates the results directory.
