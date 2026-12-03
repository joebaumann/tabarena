"""Run one original-side parity run over a directory of generated Harbor TabArena tasks.

Usage (from the repository root, see README.md):
  python harbor_parity/run_parity.py --tasks-dir <adapter>/datasets/tabarena-parity \
      --output-dir parity-runs/run1 --run-label run1 [--concurrency 6]

Each task runs in its own process (native_parity.py trial) and writes
<output-dir>/<task-name>/{native_result.json, protocol.json, agent_context.json, ...}.
Finished task directories are skipped, so an interrupted run can be resumed.
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_one(task_dir, output_dir, args):
    out = output_dir / task_dir.name
    if (out / "native_result.json").exists():
        return task_dir.name, "skipped (exists)"
    command = [sys.executable, str(HERE / "native_parity.py"), "trial",
               "--task-dir", str(task_dir), "--output-dir", str(out), "--run-label", args.run_label,
               "--agent", args.agent, "--model", args.model, "--agent-kwargs", args.agent_kwargs,
               "--extra-hosts", *args.extra_hosts]
    if args.split_cache:
        command += ["--split-cache", str(args.split_cache)]
    log = output_dir / f"{task_dir.name}.log"
    with log.open("w") as stream:
        code = subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT)
    try:
        result = json.loads((out / "native_result.json").read_text())
        return task_dir.name, f"{result['status']} {result.get('native_error')}"
    except Exception as exc:
        return task_dir.name, f"no result (exit {code}, {type(exc).__name__})"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--agent", default="claude-code")
    parser.add_argument("--model", default="bedrock/us.anthropic.claude-haiku-5-5")
    parser.add_argument("--extra-hosts", nargs="*", default=["bedrock-runtime.us-east-1.amazonaws.com"])
    parser.add_argument("--agent-kwargs", default='{"version": "2.1.333"}')
    parser.add_argument("--split-cache", type=Path, help="Optional verified copies of OpenML split ARFFs")
    parser.add_argument("--tasks", nargs="*", help="Optional task names (default: all tasks in --tasks-dir)")
    args = parser.parse_args()
    tasks = sorted(p for p in args.tasks_dir.resolve().iterdir() if (p / "task.toml").is_file())
    if args.tasks:
        tasks = [p for p in tasks if p.name in set(args.tasks)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.concurrency) as pool:
        for name, status in pool.map(lambda t: run_one(t, args.output_dir.resolve(), args), tasks):
            print(f"{name}: {status}", flush=True)


if __name__ == "__main__":
    main()
