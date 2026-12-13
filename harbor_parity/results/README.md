# TabArena parity results

The [Harbor adapter](https://github.com/harbor-index/adapters/pull/9) and its [original-side wrapper](https://github.com/joebaumann/tabarena/tree/154760f69bda306c9ffa807f8ab66b721171dcc0/harbor_parity) used `claude-code@2.1.333` with `claude-haiku-5-5` through the Amazon Bedrock profile `us.anthropic.claude-haiku-5-5`. Both sides ran the same 12 of 51 TabArena-Lite tasks nine times.

| Metric | Original (mean ± sample SEM) | Harbor (mean ± sample SEM) |
|---|---|---|
| Mean reference-relative reward ↑ | 0.9627 ± 0.0037 | 0.9636 ± 0.0039 |
| Mean improvability (%) ↓ | 3.7298 ± 0.3679 | 3.6397 ± 0.3884 |

The rewards are derived offline from the original native errors. For a scored submission with error `e` and best published fold-0 default error `b` among the eight reference methods, reward is 1 for `e ≤ b` and `b / e` otherwise. The run score averages task rewards. All 216 submissions scored without imputation.

- `original_parity/runN.json` and `harbor_parity/runN.json` contain the unchanged trial records.
- `results_collection/` contains the per-run results and the full-precision arrays in `parity_summary.json`. Run the adapter's `scripts/parity_aggregate.py` on the two sets of run files to reproduce the table.
- `oracle/result.json` preserves the 51 original oracle results and adds the rewards calculated from them offline.
- `config.yaml` contains the Harbor parity configuration.
