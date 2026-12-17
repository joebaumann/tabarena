"""Original-side (native TabArena) parity runner for the Harbor TabArena adapter.

Scenario 2 bridge: upstream TabArena owns the data, the outer split, the system
lifecycle and the scoring; the system under test is the *same* pinned CLI
agent + model + instruction that the Harbor side runs.

  data      tabarena OpenMLTaskWrapper.from_task_id + get_split_indices(fold=0, repeat=0)
  lifecycle tabarena ExternalSystemModel.fit_custom (native test shuffle/restore)
  fit       the agent in a Modal sandbox built from the task's environment image,
            launched through Harbor's own agent/environment classes (no Harbor Trial)
  predict   the agent's frozen predict.py in a *fresh* no-network sandbox from the
            same image (mirrors Harbor's separate verifier: UID 10001, 180 s wall)
  score     tabarena experiment_runner.evaluate with native labels + LabelCleaner

Harbor's verifier is never used for scoring. Its freeze/run helpers are reused
inside the prediction sandbox only, so both sides impose identical prediction
limits.

Subcommands:
  check-data  verify native split == Harbor task files (values and row order)
  trial       one native parity trial -> native_result.json

See harbor_parity/README.md for setup and reproduction commands.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import traceback
import uuid

import numpy as np
import pandas as pd
from autogluon.core.data.label_cleaner import LabelCleaner
from autogluon.core.metrics import get_metric
from tabarena.benchmark.exec_models.external import ExternalSystemModel
from tabarena.benchmark.experiment.experiment_runner import evaluate
from tabarena.benchmark.task.openml.task_wrapper import OpenMLTaskWrapper

PIN = "bfa8c50c17885e5b722d75ce5bcb5db3822257a3"
HARBOR_VERSION = "0.26.0"
DEFAULT_AGENT = "claude-code"
DEFAULT_MODEL = "bedrock/us.anthropic.claude-haiku-5-5"
DEFAULT_AGENT_KWARGS = {"version": "2.1.333"}
DEFAULT_EXTRA_HOSTS = ["bedrock-runtime.us-east-1.amazonaws.com"]  # as in tabarena_parity.yaml
SANDBOX_KWARGS = {"sandbox_timeout_secs": 4200, "sandbox_idle_timeout_secs": 600}

PREDICT_HELPER = r'''
import json, os, sys, tempfile, shutil
from pathlib import Path
sys.path.insert(0, "/tmp/native")
import verifier  # adapter helper: freeze_submission / run_predictor only (no scoring)
out = Path("/tmp/native/out"); out.mkdir(parents=True, exist_ok=True)
status = {"status": "error"}
try:
    with tempfile.TemporaryDirectory(prefix="tabarena-native-predict-") as tmp:
        base = Path(tmp); base.chmod(0o711)
        bundle, query, scratch = (base / n for n in ("bundle", "query", "scratch"))
        status["submission_sha256"] = verifier.freeze_submission("/workspace/submission", bundle)
        shutil.copytree("/tmp/native/query", query)
        for p in query.iterdir(): p.chmod(0o444)
        query.chmod(0o555)
        scratch.mkdir(mode=0o700); os.chown(scratch, verifier.PREDICT_UID, verifier.PREDICT_GID)
        predicted = verifier.run_predictor(bundle, query, scratch)
        if predicted.is_symlink() or not predicted.is_file():
            raise verifier.InvalidSubmission("Expected a regular predictions.json")
        shutil.copyfile(predicted, out / "predictions.json")
        status = {**status, "status": "predicted"}
        log = base / "predictor.log"
        if log.exists(): shutil.copyfile(log, out / "predictor.log")
except verifier.InvalidSubmission as exc:
    status = {**status, "status": "invalid_submission", "error": f"{type(exc).__name__}: {exc}"[-3000:]}
(out / "status.json").write_text(json.dumps(status))
'''


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Loop:
    """One background event loop so sync TabArena callbacks can drive async Harbor APIs."""

    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result()

    def close(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=10)


# ----------------------------------------------------------------------------- data


SPLIT_CACHE = None  # set from --split-cache
SPLIT_SOURCE = {}


def seed_openml_split(task_id, task_dir=None):
    """Use OpenML's official split ARFF from a verified local copy if the live
    api_splits endpoint is unavailable (it returned an HTML error page on 2026-12-01).
    The copy must match the sha256 recorded in the Harbor task's tests/manifest.json,
    i.e. be byte-identical to the file the adapter generated the task from.
    openml-python and TabArena still parse it and derive the split indices."""
    import openml

    target = Path(openml.config.get_cache_directory()) / "tasks" / str(task_id) / "datasplits.arff"
    valid = target.is_file() and target.read_bytes()[:9].lower() == b"@relation"
    if valid:
        SPLIT_SOURCE[task_id] = f"openml cache {target} (sha256 {sha(target)})"
        return
    if SPLIT_CACHE is None or task_dir is None:
        target.unlink(missing_ok=True)
        SPLIT_SOURCE[task_id] = "live OpenML download"
        return
    name = f"splits_{task_id}.arff"
    record = json.loads((Path(task_dir) / "tests/manifest.json").read_text())["assets"][name]
    source = Path(SPLIT_CACHE) / name
    if sha(source) != record["sha256"]:
        raise ValueError(f"{name} does not match the sha256 recorded for the Harbor task")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    SPLIT_SOURCE[task_id] = (f"official OpenML split ARFF {record['url']} (sha256 {record['sha256']}) "
                             "seeded into openml cache; live api_splits endpoint unavailable")


def native_split(task_id, task_dir=None):
    """TabArena's own loader and official outer split (repeat 0, fold 0)."""
    task = OpenMLTaskWrapper.from_task_id(int(task_id))
    seed_openml_split(int(task_id), task_dir)  # after the task fetch, which resets its cache dir
    X, y = task.get_X_y()
    train_idx, test_idx = task.get_split_indices(fold=0, repeat=0)
    take = lambda frame, idx: frame.iloc[idx].reset_index(drop=True)  # noqa: E731
    return task, take(X, train_idx), take(y, train_idx), take(X, test_idx), take(y, test_idx)


def json_cell(value, numeric, integer):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if numeric:
        return int(value) if integer and float(value).is_integer() else float(value)
    return str(value)


def frame_to_rows(frame, metadata):
    """Typed JSON rows in the instruction's format; null is missing."""
    kinds = {f["name"]: f["type"] for f in metadata["features"]}
    columns = []
    for name in frame.columns:
        numeric = kinds.get(name, "numeric") == "numeric"
        integer = pd.api.types.is_integer_dtype(frame[name].dtype)
        columns.append([json_cell(v, numeric, integer) for v in frame[name].tolist()])
    return [list(row) for row in zip(*columns)] if columns else []


def compare_rows(native_rows, harbor_rows, label):
    """Value-level equality; numbers compared as float64, everything else as strings."""
    if len(native_rows) != len(harbor_rows):
        return {"equal": False, "reason": f"{label}: row count {len(native_rows)} != {len(harbor_rows)}"}
    mismatches, max_abs = 0, 0.0
    first = None
    for i, (a_row, b_row) in enumerate(zip(native_rows, harbor_rows)):
        if len(a_row) != len(b_row):
            return {"equal": False, "reason": f"{label}: width mismatch at row {i}"}
        for j, (a, b) in enumerate(zip(a_row, b_row)):
            if a is None or b is None:
                ok = a is None and b is None
            elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
                diff = abs(float(a) - float(b))
                max_abs = max(max_abs, diff)
                ok = diff <= 1e-9 * max(1.0, abs(float(b)))
            else:
                ok = str(a) == str(b)
            if not ok:
                mismatches += 1
                first = first or {"row": i, "col": j, "native": a, "harbor": b}
    return {"equal": mismatches == 0, "mismatches": mismatches, "max_abs_numeric_diff": max_abs,
            "first_mismatch": first}


def check_data(task_dir):
    metadata = json.loads((task_dir / "environment/data/metadata.json").read_text())
    if metadata["upstream_commit"] != PIN:
        raise ValueError("Task pin differs from this runner")
    _, X, y, X_test, y_test = native_split(metadata["task_id"], task_dir)
    features = [f["name"] for f in metadata["features"]]
    report = {"task_id": metadata["task_id"], "dataset": metadata["dataset_name"],
              "native_columns_match": list(X.columns) == features}
    harbor_train = json.loads((task_dir / "environment/data/train.json").read_text())
    harbor_test = json.loads((task_dir / "tests/test.json").read_text())
    harbor_labels = json.loads((task_dir / "tests/test_labels.json").read_text())
    target_kind = "numeric" if metadata["problem_type"] == "regression" else "categorical"
    train_meta = {**metadata, "features": metadata["features"] + [{"name": metadata["target"], "type": target_kind}]}
    native_train = frame_to_rows(pd.concat([X[features], y.rename(metadata["target"])], axis=1), train_meta)
    report["train"] = compare_rows(native_train, harbor_train["data"], "train")
    report["test_features"] = compare_rows(frame_to_rows(X_test[features], metadata), harbor_test["data"], "test")
    label_kind = "numeric" if metadata["problem_type"] == "regression" else "categorical"
    native_labels = [[json_cell(v, label_kind == "numeric", False)] for v in y_test.tolist()]
    report["test_labels"] = compare_rows(native_labels, [[v] for v in harbor_labels], "labels")
    report["split_source"] = SPLIT_SOURCE.get(int(metadata["task_id"]))
    report["equal"] = bool(report["native_columns_match"] and report["train"]["equal"]
                           and report["test_features"]["equal"] and report["test_labels"]["equal"])
    return report


# ----------------------------------------------------------------------------- remote


def harbor_objects(task_dir, agent, model, agent_kwargs, extra_hosts):
    from harbor.models.task.config import VerifierEnvironmentMode
    from harbor.models.task.task import Task
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig, VerifierConfig
    from harbor.trial.network_policy import resolve_trial_network_plan

    if importlib.metadata.version("harbor") != HARBOR_VERSION:
        raise RuntimeError(f"Requires harbor=={HARBOR_VERSION}")
    task = Task(task_dir)
    agent_config = AgentConfig(name=agent, model_name=model, kwargs=agent_kwargs,
                               extra_allowed_hosts=list(extra_hosts))
    env_config = EnvironmentConfig(type="modal", delete=True,
                                   kwargs={"app_name": "tabarena-parity-native", **SANDBOX_KWARGS})
    plan = resolve_trial_network_plan(task.config, agent_config, env_config, VerifierConfig(), None,
                                      verifier_mode=VerifierEnvironmentMode.SEPARATE)
    # Same as Harbor's Trial._network_plan: allow the agent's resolved inference host
    # (e.g. ANTHROPIC_BASE_URL) during the agent phase.
    from dataclasses import replace
    from harbor.agents.factory import AgentFactory
    from harbor.trial.network_policy import add_inference_hosts, inference_endpoint_host
    with tempfile.TemporaryDirectory() as logs:
        probe = AgentFactory.create_agent_from_config(agent_config, logs_dir=Path(logs))
        host = inference_endpoint_host(probe.model_connection.inference_base_url)
    if host is not None:
        plan = replace(plan, agent_phase=add_inference_hosts(plan.agent_phase, [host]))
    return task, agent_config, env_config, plan


async def remote_fit(task, agent_config, env_config, plan, output, protocol):
    """Fit phase: same image, instruction, agent and network phases as a Harbor trial."""
    from harbor.agents.factory import AgentFactory
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.agent.context import AgentContext
    from harbor.models.trial.paths import TrialPaths

    paths = TrialPaths(trial_dir=output / "fit")
    paths.mkdir()
    session = f"tabarena-native-{uuid.uuid4().hex[:12]}"
    env = EnvironmentFactory.create_environment_from_config(
        env_config, environment_dir=task.paths.environment_dir, environment_name=task.short_name,
        session_id=session, trial_paths=paths, task_env_config=task.config.environment,
        network_policy=plan.agent_env_baseline, phase_network_policies=[plan.agent_phase])
    context, agent, started = AgentContext(), None, time.monotonic()
    submission = output / "submission"
    fit = protocol.setdefault("fit", {"session_id": session})
    try:
        await asyncio.wait_for(env.start(force_build=False), timeout=float(task.config.environment.build_timeout_sec))
        fit["provision_seconds"] = time.monotonic() - started
        await env.exec("mkdir -p /logs/agent /workspace/submission", user="root")
        agent = AgentFactory.create_agent_from_config(agent_config, logs_dir=paths.agent_dir)
        agent.session_id = session + "__agent"
        with env.scoped_exec_env(agent.extra_env):
            await asyncio.wait_for(agent.setup(environment=env), timeout=600)
            fit["setup_seconds"] = time.monotonic() - started - fit["provision_seconds"]
            await env.set_network_policy(plan.agent_phase)
            # Same as Harbor's Trial._configure_web_tools: a restricted network disables the
            # agent's native web tools (Claude Code: --disallowedTools WebSearch,WebFetch).
            from harbor.models.task.config import NetworkMode
            await agent.set_web_tools_disabled(plan.agent_phase.network_mode != NetworkMode.PUBLIC, env)
            agent_started = time.monotonic()
            try:
                await asyncio.wait_for(agent.run(instruction=task.instruction, environment=env, context=context),
                                       timeout=float(task.config.agent.timeout_sec))
            except Exception as exc:  # Harbor grades after agent errors/timeouts too
                fit["agent_exception"] = f"{type(exc).__name__}: {exc}"[-2000:]
            fit["agent_seconds"] = time.monotonic() - agent_started
            await env.set_network_policy(plan.agent_env_baseline)
        submission.mkdir()
        try:
            await asyncio.wait_for(env.download_dir("/workspace/submission", submission), timeout=300)
        except Exception as exc:
            fit["download_exception"] = f"{type(exc).__name__}: {exc}"[-2000:]
        return submission
    finally:
        try:
            try:
                await asyncio.wait_for(env.download_dir("/logs/agent", paths.agent_dir), timeout=120)
                if agent is not None:
                    agent.populate_context_post_run(context)
            except Exception as exc:
                fit["log_collection_error"] = str(exc)[-1000:]
            save(output / "agent_context.json", context.model_dump(mode="json"))
            fit["remote_total_seconds"] = time.monotonic() - started
        finally:
            await asyncio.wait_for(env.stop(delete=True), timeout=180)


async def remote_predict(task, env_config, plan, submission, query_dir, output, protocol):
    """Fresh no-network sandbox from the same image, like Harbor's separate verifier."""
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.trial.paths import TrialPaths

    paths = TrialPaths(trial_dir=output / "predict")
    paths.mkdir()
    session = f"tabarena-native-predict-{uuid.uuid4().hex[:12]}"
    env = EnvironmentFactory.create_environment_from_config(
        env_config, environment_dir=task.paths.environment_dir, environment_name=task.short_name,
        session_id=session, trial_paths=paths, task_env_config=task.config.environment,
        network_policy=plan.verifier_env_baseline or plan.verifier_phase,
        phase_network_policies=[plan.verifier_phase])
    started = time.monotonic()
    pred = protocol.setdefault("predict", {"session_id": session})
    local_out = output / "predict_out"
    try:
        await asyncio.wait_for(env.start(force_build=False), timeout=float(task.config.environment.build_timeout_sec))
        await env.set_network_policy(plan.verifier_phase)
        setup = await env.exec(
            "rm -rf /workspace/submission /tmp/native && mkdir -p /workspace/submission /tmp/native/query",
            user="root",
        )
        if setup.return_code != 0:
            raise RuntimeError(f"Prediction sandbox setup failed (exit {setup.return_code})")
        if any(submission.iterdir()):
            await env.upload_dir(submission, "/workspace/submission")
        await env.upload_dir(query_dir, "/tmp/native/query")
        await env.upload_file(task.paths.tests_dir / "verifier.py", "/tmp/native/verifier.py")
        helper = output / "predict_helper.py"
        helper.write_text(PREDICT_HELPER)
        await env.upload_file(helper, "/tmp/native/predict_helper.py")
        result = await env.exec("cd /tmp/native && python -I predict_helper.py", user="root", timeout_sec=300)
        pred["helper_return_code"] = result.return_code
        pred["helper_stderr_tail"] = (result.stderr or "")[-2000:]
        if result.return_code != 0:
            raise RuntimeError(f"Prediction helper failed (exit {result.return_code})")
        local_out.mkdir()
        await env.download_dir("/tmp/native/out", local_out)
        pred["seconds"] = time.monotonic() - started
        return json.loads((local_out / "status.json").read_text()), local_out
    finally:
        await asyncio.wait_for(env.stop(delete=True), timeout=180)


# ----------------------------------------------------------------------------- system


class AgentBuiltSystem(ExternalSystemModel):
    """The agent-built predictor as a TabArena external system."""

    def __init__(self, *, runner, metadata, training_X, training_y, **kwargs):
        super().__init__(**kwargs)
        self.runner, self.metadata = runner, metadata
        self.training_X, self.training_y = training_X, training_y
        self.submission, self.cache = None, None

    def _fit_system(self, X, y, *, target_name, problem_type, eval_metric, validation_metadata,
                    num_cpus, num_gpus, memory_limit, time_limit, random_state=None):
        # fit_custom may normalize dtypes (e.g. categorical label -> object); compare values.
        pd.testing.assert_frame_equal(X, self.training_X, check_dtype=False, check_categorical=False)
        pd.testing.assert_series_equal(y.astype(str), self.training_y.astype(str), check_names=False)
        if target_name != self.metadata["target"] or problem_type != self.metadata["problem_type"]:
            raise ValueError("Native fit contract disagrees with task metadata")
        self.submission = self.runner.fit()
        return self

    def _respond(self, X):
        if self.cache is not None:
            if not self.cache[0].equals(X):
                raise ValueError("Unexpected second, different prediction batch")
            return self.cache[1]
        if not X.index.equals(pd.RangeIndex(len(X))):
            raise ValueError("Native test index reset did not occur")
        predicted = self.runner.predict(self.submission, X)
        self.cache = (X.copy(), predicted)
        return predicted

    def _predict(self, X):
        return pd.Series(self._respond(X)[:, 0], index=X.index)

    def _predict_proba(self, X):
        return pd.DataFrame(self._respond(X), columns=self.metadata["classes"], index=X.index)


class InvalidSubmission(RuntimeError):
    pass


class Runner:
    def __init__(self, args, metadata, output, protocol):
        self.loop = Loop()
        self.metadata, self.output, self.protocol = metadata, output, protocol
        self.task, self.agent_config, self.env_config, self.plan = harbor_objects(
            args.task_dir, args.agent, args.model, args.agent_kwargs, args.extra_hosts)
        self.verifier = load_module(args.task_dir / "tests/verifier.py", "tabarena_contract")
        protocol.update({
            "agent": self.agent_config.model_dump(mode="json"),
            "environment": self.env_config.model_dump(mode="json"),
            "network_agent_phase": self.plan.agent_phase.model_dump(mode="json"),
            "network_predict_phase": self.plan.verifier_phase.model_dump(mode="json"),
            "instruction_sha256": sha(self.task.paths.instruction_path),
            "dockerfile_sha256": sha(self.task.paths.environment_dir / "Dockerfile"),
            "train_json_sha256": sha(self.task.paths.environment_dir / "data/train.json"),
        })

    def fit(self):
        return self.loop.run(remote_fit(self.task, self.agent_config, self.env_config, self.plan,
                                        self.output, self.protocol))

    def predict(self, submission, X):
        features = [f["name"] for f in self.metadata["features"]]
        if list(X.columns) != features:
            raise ValueError("Native test columns differ from task features")
        query = self.output / "native_query"
        query.mkdir()
        rows = frame_to_rows(X, self.metadata)
        (query / "test.json").write_text(json.dumps({"columns": features, "data": rows}, allow_nan=False))
        X.to_csv(query / "test.csv", index=False)
        (query / "metadata.json").write_text(json.dumps(self.metadata))
        self.protocol["query_sha256"] = sha(query / "test.json")
        status, out = self.loop.run(remote_predict(self.task, self.env_config, self.plan, submission,
                                                   query, self.output, self.protocol))
        self.protocol["predict"]["status"] = status
        if status.get("status") == "invalid_submission":
            raise InvalidSubmission(status.get("error", "prediction failed"))
        if status.get("status") != "predicted":
            raise RuntimeError(f"Unexpected prediction helper status: {status.get('status')!r}")
        rows_out = len(X)
        width = 1 if self.metadata["problem_type"] == "regression" else len(self.metadata["classes"])
        limit = min(self.verifier.MAX_OUTPUT_BYTES, 1024 * 1024 + rows_out * width * 32)
        try:
            value = self.verifier.read_json(out / "predictions.json", limit)
            return self.verifier.validate_predictions(value, self.metadata, rows_out)
        except self.verifier.InvalidSubmission as exc:
            raise InvalidSubmission(str(exc)) from exc


def run_trial(args):
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((args.task_dir / "environment/data/metadata.json").read_text())
    native_root = Path(inspect.getfile(ExternalSystemModel)).resolve().parents[2]
    protocol = {
        "side": "original (native TabArena)",
        "native_source_pin": PIN,
        "native_source_root": str(native_root),
        "task": metadata["dataset_name"], "task_id": metadata["task_id"],
        "run_label": args.run_label,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "harbor_version": importlib.metadata.version("harbor"),
        "autogluon_core": importlib.metadata.version("autogluon.core"),
    }
    result = {"status": "error", "task_id": metadata["task_id"], "dataset": metadata["dataset_name"],
              "problem_type": metadata["problem_type"], "metric": metadata["metric"], "run_label": args.run_label}
    runner = None
    try:
        _, X, y, X_test, y_test = native_split(metadata["task_id"], args.task_dir)
        features = [f["name"] for f in metadata["features"]]
        X = X[features]
        X_test = X_test[features]
        protocol["split_source"] = SPLIT_SOURCE.get(int(metadata["task_id"]))
        scorer = get_metric(metadata["metric"], problem_type=metadata["problem_type"])
        runner = Runner(args, metadata, output, protocol)
        system = AgentBuiltSystem(
            runner=runner, metadata=metadata, training_X=X, training_y=y,
            problem_type=metadata["problem_type"], eval_metric=scorer,
            validation_metadata={"target_name": metadata["target"]},
            fit_kwargs={"num_cpus": 2, "num_gpus": 0, "memory_limit": 4,
                        "time_limit": float(runner.task.config.agent.timeout_sec)})
        try:
            out = system.fit_custom(X=X, y=y, X_test=X_test, split_seed=metadata["seed"])
            error = evaluate(y_true=y_test, y_pred=out["predictions"], y_pred_proba=out["probabilities"],
                             scorer=scorer, problem_type=metadata["problem_type"],
                             label_cleaner=LabelCleaner.construct(problem_type=metadata["problem_type"], y=y))
            result.update(status="scored", native_error=float(error),
                          fit_custom={k: v for k, v in out.items() if k not in ("predictions", "probabilities")})
            # Cross-check only (not used for the result): the Harbor verifier's scorer on the
            # same native-order predictions must agree with TabArena's evaluate.
            values = (out["probabilities"].to_numpy() if out["probabilities"] is not None
                      else out["predictions"].to_numpy().reshape(-1, 1))
            harbor_error = runner.verifier.native_score(values, y_test.tolist(), metadata, y.tolist())["native_error"]
            result["harbor_scorer_cross_check"] = {"harbor_verifier_error": harbor_error,
                                                   "abs_diff": abs(harbor_error - float(error)),
                                                   "agrees_1e-12": abs(harbor_error - float(error)) <= 1e-12}
            save(output / "predictions_native_order.json", values.tolist())
        except InvalidSubmission as exc:
            result.update(status="invalid_submission", error=str(exc)[-2000:])
        finally:
            system.cleanup()
    except BaseException as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}"[-3000:],
                      traceback=traceback.format_exc()[-6000:])
        if not isinstance(exc, Exception):
            raise
    finally:
        protocol["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save(output / "protocol.json", protocol)
        save(output / "native_result.json", result)
        if runner is not None:
            runner.loop.close()
    print(json.dumps({k: result.get(k) for k in ("dataset", "run_label", "status", "native_error", "error")}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check-data")
    c.add_argument("--task-dir", type=Path, required=True, nargs="+")
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--split-cache", type=Path)
    t = sub.add_parser("trial")
    t.add_argument("--task-dir", type=Path, required=True)
    t.add_argument("--output-dir", type=Path, required=True)
    t.add_argument("--run-label", default="run1")
    t.add_argument("--agent", default=DEFAULT_AGENT)
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.add_argument("--agent-kwargs", type=json.loads, default=DEFAULT_AGENT_KWARGS)
    t.add_argument("--extra-hosts", nargs="*", default=DEFAULT_EXTRA_HOSTS)
    t.add_argument("--split-cache", type=Path)
    args = parser.parse_args()
    global SPLIT_CACHE
    SPLIT_CACHE = args.split_cache
    if args.command == "check-data":
        reports = []
        for task_dir in args.task_dir:
            try:
                reports.append(check_data(task_dir.resolve()))
            except Exception as exc:
                reports.append({"task_dir": str(task_dir), "equal": False, "error": f"{type(exc).__name__}: {exc}"})
            print(json.dumps({k: reports[-1].get(k) for k in ("dataset", "equal", "error")}))
        save(args.output, reports)
    else:
        args.task_dir = args.task_dir.resolve()
        run_trial(args)


if __name__ == "__main__":
    main()
