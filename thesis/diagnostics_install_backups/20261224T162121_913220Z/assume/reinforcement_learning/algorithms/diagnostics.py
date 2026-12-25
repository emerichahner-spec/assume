"""Opt-in descriptive diagnostics for ASSUME MATD3 training.

The hooks observe the existing forward pass; no extra inference or random
sampling is performed. Measurements use detached tensors and do not replace the
existing rl_grad_params logging. Set ASSUME_DIAGNOSTICS_FILE to enable output.
"""

import json
import math
import os
from collections import defaultdict
from contextlib import contextmanager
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


def save_diagnostics(data):
    path = os.getenv("ASSUME_DIAGNOSTICS_FILE")
    if not path:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Flag non-finite statistics rather than silently presenting them as zeros.
    safe = _json_safe(data)
    safe["nonfinite_detected"] = safe != data
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(safe, allow_nan=False) + "\n")
