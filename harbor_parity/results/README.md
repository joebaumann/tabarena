# TabArena parity results (Harbor adapter)

Adapter: [harbor-index/adapters#9](https://github.com/harbor-index/adapters/pull/9).
`claude-code@2.1.333` + `us.anthropic.claude-haiku-5-5` (Amazon Bedrock) on both sides; 12 of 51 TabArena-Lite
tasks (`--split parity`), 9 runs per side. The original side was run with `harbor_parity/` in this repository.

| Side | Mean improvability (%) ± sample SEM |
|---|---|
| Original | 3.7298 ± 0.3679 |
| Harbor | 3.6397 ± 0.3884 |

- `results_collection/`: per-run results (per-task native errors) and `parity_summary.json`.
- `harbor_parity/runN.json`, `original_parity/runN.json`: per-trial records (native error, status, agent time, tokens).
- `oracle/result.json`: 51-task oracle (51 trials).
- `config.yaml`: Harbor parity config.
