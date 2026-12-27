"""Automatic descriptive diagnostics for ASSUME MATD3 training.

The hooks observe the existing forward pass; no extra inference or random
sampling is performed. Measurements use detached tensors and do not replace the
existing rl_grad_params logging. Each training run has a separate output file.
"""

import json
import math
import hashlib
import re
import uuid
import weakref
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

import torch as th
from torch import nn


def tensor_stats(x):
    """Population statistics over values, and feature SD per observation."""
    x = x.detach().float()
    result = {
        "mean": x.mean().item(),
        "std": x.std(unbiased=False).item(),
        "min": x.min().item(),
        "max": x.max().item(),
    }
    # Feature-wise SD is meaningful for a hidden layer, not a scalar Q-value.
    if x.ndim > 0 and x.shape[-1] > 1:
        feature_std = x.std(dim=-1, unbiased=False)
        result["mean_feature_std"] = feature_std.mean().item()
        result["min_feature_std"] = feature_std.min().item()
        result["zero_fraction"] = (x == 0).float().mean().item()
    return result


def _named_layers(model):
    """Keep matching Linear-layer keys when inserting LN in ModuleLists.

    For example q1_layers.1 (baseline) and q1_layers.2 (with LN) both
    become q1_layers.linear_2. LN layers have their own ordinal sequence.
    Named actor modules such as FC1/LN1 retain their original names.
    """
    counters = defaultdict(int)
    for name, module in model.named_modules():
        parent, _, leaf = name.rpartition(".")
        if leaf.isdigit() and isinstance(module, (nn.Linear, nn.LayerNorm)):
            kind = "linear" if isinstance(module, nn.Linear) else "layernorm"
            counters[parent, kind] += 1
            name = f"{parent}.{kind}_{counters[parent, kind]}".strip(".")
        yield name, module


@contextmanager
def record_activations(model, data, prefix):
    """Capture input/output of Linear and LN layers in an existing forward."""
    if data is None:
        yield
        return

    handles = []

    def make_hook(name):
        def hook(module, inputs, output):
            data[f"{prefix}.{name}.input"] = tensor_stats(inputs[0])
            data[f"{prefix}.{name}.output"] = tensor_stats(output)
        return hook

    try:
        for name, module in _named_layers(model):
            if isinstance(module, (nn.Linear, nn.LayerNorm)):
                handles.append(module.register_forward_hook(make_hook(name)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def record_gradients(model, data, prefix):
    """Parameter-gradient L2 and RMS for each module plus the whole model."""
    total_squared = None
    total_count = 0
    for name, module in _named_layers(model):
        grads = [
            p.grad.detach().float().reshape(-1)
            for p in module.parameters(recurse=False)
            if p.grad is not None
        ]
        if not grads:
            continue
        g = th.cat(grads)
        squared = g.square().sum()
        key = f"{prefix}.{name}".rstrip(".")
        data[f"{key}.grad_l2"] = squared.sqrt().item()
        data[f"{key}.grad_rms"] = (squared / g.numel()).sqrt().item()
        data[f"{key}.grad_count"] = g.numel()
        total_squared = squared if total_squared is None else total_squared + squared
        total_count += g.numel()
    if total_squared is not None:
        data[f"{prefix}.measured_total_grad_l2"] = total_squared.sqrt().item()
        data[f"{prefix}.measured_total_grad_rms"] = (
            total_squared / total_count
        ).sqrt().item()
        data[f"{prefix}.total_grad_count"] = total_count


def snapshot_parameters(model):
    return {
        name: p.detach().clone()
        for name, p in model.named_parameters()
    }


def parameter_update_norm(model, before):
    """L2 of actual parameter displacement over one optimizer.step()."""
    squared_norm = None
    for name, p in model.named_parameters():
        delta = (p.detach() - before[name]).float().square().sum()
        squared_norm = delta if squared_norm is None else squared_norm + delta
    return squared_norm.sqrt().item() if squared_norm is not None else 0.0


def record_ln_parameters(model, data, prefix):
    for name, module in _named_layers(model):
        if isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                data[f"{prefix}.{name}.gamma"] = tensor_stats(module.weight)
            if module.bias is not None:
                data[f"{prefix}.{name}.beta"] = tensor_stats(module.bias)


def _json_safe(value):
    """Preserve valid JSON even if a diverging run produces NaN/Inf."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    return value


def _safe_simulation_name(name):
    """Filesystem-safe folder component, including on Windows."""
    text = str(name) if name is not None else "unidentified_simulation"
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", text).strip(". ")[:100]
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}
    if not cleaned or cleaned.split(".")[0].upper() in reserved:
        cleaned = "simulation_" + cleaned
    if cleaned != text:
        cleaned += "_" + hashlib.sha256(text.encode()).hexdigest()[:10]
    return cleaned


class DiagnosticsSession:
    """One session and independent update counter per training run."""

    def __init__(self, simulation_id=None, source="run_learning"):
        self.simulation_id = str(simulation_id) if simulation_id is not None else None
        now = datetime.now(timezone.utc)
        self.run_id = now.strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
        folder = (Path.cwd() / "thesis" / "results" /
                  _safe_simulation_name(self.simulation_id) / "diagnostics" / self.run_id)
        folder.mkdir(parents=True, exist_ok=False)
        self.path = folder / "diagnostics.jsonl"
        self.path.touch(exist_ok=False)
        self.metadata_path = folder / "metadata.json"
        self.global_update = 0
        self.global_actor_updates = 0
        self.records = 0
        self.metadata = {
            "simulation_id": self.simulation_id,
            "run_id": self.run_id,
            "started_utc": now.isoformat(),
            "source": source,
            "sampling": "first 100 critic updates, then every 50th critic or actor update",
            "status": "running",
        }
        self._write_metadata()
        print(f"[ASSUME diagnostics] {self.path}", flush=True)

    def _write_metadata(self):
        tmp = self.metadata_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(self.metadata_path)

    def next_update(self, actor_due):
        # Do not change TD3's local update counter or delayed-update schedule.
        self.global_update += 1
        if actor_due:
            self.global_actor_updates += 1
        return (self.global_update <= 100 or self.global_update % 50 == 0
                or (actor_due and self.global_actor_updates % 50 == 0))

    def save(self, data):
        safe = _json_safe(data)
        safe["nonfinite_detected"] = safe != data
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(safe, allow_nan=False) + "\n")
        self.records += 1

    def finish(self, status):
        self.metadata.update(status=status, ended_utc=datetime.now(timezone.utc).isoformat(),
                             critic_updates=self.global_update,
                             actor_updates=self.global_actor_updates, records=self.records)
        self._write_metadata()


# ASSUME recreates its learning role between training episodes. The standard
# runner keeps one session alive for the entire call, not one per role instance.
_active_session = None
_fallback_sessions = weakref.WeakKeyDictionary()


def diagnostics_run(function):
    """Wrap ASSUME's synchronous run_learning entry point once per run."""
    @wraps(function)
    def wrapped(world, *args, **kwargs):
        global _active_session
        if _active_session is not None:
            raise RuntimeError("Parallel training in one process is not supported by "
                               "the diagnostics wrapper; use separate processes.")
        simulation_id = world.scenario_data.get("simulation_id")
        session = DiagnosticsSession(simulation_id)
        _active_session = session
        status = "interrupted"
        try:
            result = function(world, *args, **kwargs)
            status = "returned"
            return result
        finally:
            _active_session = None
            session.finish(status)
    return wrapped


def get_diagnostics_session(learning_role):
    """Prefer the runner session; otherwise use the persistent replay buffer.

    The fallback supports direct update_policy calls and custom launchers. If
    there is no explicit simulation ID, the unique file is labelled unidentified
    instead of guessing its scenario or seed. Its metadata is not finalized.
    """
    if _active_session is not None:
        return _active_session
    buffer = learning_role.buffer
    try:
        session = _fallback_sessions.get(buffer)
        if session is None:
            sim = getattr(learning_role, "simulation_id", None)
            session = DiagnosticsSession(sim, source="replay_buffer_fallback")
            _fallback_sessions[buffer] = session
        return session
    except TypeError as exc:
        raise RuntimeError("Install the automatic diagnostics run_learning integration; "
                           "this custom replay buffer cannot be tracked safely.") from exc


def save_diagnostics(data, session):
    session.save(data)
