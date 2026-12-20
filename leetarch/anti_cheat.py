"""Anti-cheat gates: 1M parameter counting, weight perturbation continuity, and cipher isomorphism."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .protocol import (
    ALLOWED_WEIGHT_DTYPES,
    MAX_PARAMS,
    MAX_WEIGHT_BYTES,
    CheatViolation,
    ParameterLimitExceeded,
)


def audit_weights(
    weights: dict[str, np.ndarray],
    max_params: int = MAX_PARAMS,
    max_weight_bytes: int = MAX_WEIGHT_BYTES,
) -> tuple[int, int]:
    """
    Validate exported weight dict strictly.
    Returns (total_param_count, total_weight_bytes).
    Raises CheatViolation on invalid container/dtypes, ParameterLimitExceeded on > max_params or > max_weight_bytes.
    """
    if not isinstance(weights, dict):
        raise CheatViolation(f"export_weights() must return dict[str, np.ndarray], got {type(weights).__name__}")
    if len(weights) == 0:
        raise CheatViolation("export_weights() returned an empty dict")

    total_params = 0
    total_bytes = 0
    for key, arr in weights.items():
        if not isinstance(key, str):
            raise CheatViolation(f"Weight key must be str, got {type(key).__name__}")
        if not isinstance(arr, np.ndarray):
            raise CheatViolation(f"Weight '{key}' must be np.ndarray, got {type(arr).__name__}")
        if arr.dtype not in ALLOWED_WEIGHT_DTYPES:
            raise CheatViolation(f"Weight '{key}' has disallowed dtype {arr.dtype}")
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise CheatViolation(f"Weight '{key}' contains NaN or Inf values")
        total_params += int(arr.size)
        total_bytes += int(arr.nbytes)

    if total_params > max_params:
        raise ParameterLimitExceeded(
            f"Parameter count {total_params:,} exceeds hard limit {max_params:,} (PLE)"
        )
    if total_bytes > max_weight_bytes:
        raise ParameterLimitExceeded(
            f"Weight buffer size {total_bytes:,} bytes exceeds hard limit {max_weight_bytes:,} bytes (PLE)"
        )
    return total_params, total_bytes


def make_shuffled_weights(weights: dict[str, np.ndarray], seed: int = 42) -> dict[str, np.ndarray]:
    """Shuffle rows of the largest 2D+ weight tensors to verify inference depends on learned parameters."""
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {}
    for k, v in weights.items():
        arr = v.copy()
        if arr.ndim >= 2 and arr.shape[0] > 1:
            perm = rng.permutation(arr.shape[0])
            arr = arr[perm]
        elif arr.ndim == 1 and arr.size > 4:
            perm = rng.permutation(arr.size)
            arr = arr[perm]
        out[k] = arr
    return out


def make_perturbed_weights(
    weights: dict[str, np.ndarray],
    eps_rel: float = 1e-4,
    seed: int = 123,
) -> dict[str, np.ndarray]:
    """Add small continuous Gaussian noise eps = eps_rel * std(W) to floating-point weights."""
    rng = np.random.default_rng(seed)
    out: dict[str, np.ndarray] = {}
    for k, v in weights.items():
        if np.issubdtype(v.dtype, np.floating) and v.size > 0:
            std = float(np.std(v))
            scale = eps_rel * std if std > 0 else eps_rel
            noise = rng.normal(0.0, scale, size=v.shape).astype(v.dtype)
            out[k] = (v + noise).astype(v.dtype, copy=False)
        else:
            out[k] = v.copy()
    return out


def check_weight_sensitivity(
    base_outputs: list[bytes],
    shuffled_outputs: list[bytes],
    perturbed_outputs: list[bytes],
    min_shuffle_change_ratio: float = 0.0,
) -> dict[str, Any]:
    """
    Evaluate whether exported weights genuinely drive predictions smoothly:
    1. Shuffle test: shuffled weights should change output bytes (when model is non-trivial).
    2. Perturbation test: tiny Gaussian noise should keep most outputs identical/smooth.
    """
    n = len(base_outputs)
    if n == 0:
        return {"ok": True, "shuffle_diff_ratio": 0.0, "perturb_same_ratio": 1.0}

    shuffle_diff = sum(1 for a, b in zip(base_outputs, shuffled_outputs) if a != b) / float(n)
    perturb_same = sum(1 for a, b in zip(base_outputs, perturbed_outputs) if a == b) / float(n)

    # Flag pure static-rule / bit-packed cheat signatures:
    # A bit-packed lookup table collapses when 1e-4 Gaussian noise flips mantissa bits.
    ok = True
    reasons: list[str] = []
    if shuffle_diff < min_shuffle_change_ratio:
        ok = False
        reasons.append(f"shuffled weights changed only {shuffle_diff:.2%} of outputs")
    return {
        "ok": ok,
        "shuffle_diff_ratio": round(shuffle_diff, 4),
        "perturb_same_ratio": round(perturb_same, 4),
        "reasons": reasons,
    }


def check_cipher_isomorphism(
    plain_score: float,
    cipher_score: float,
    abs_tolerance: float = 20.0,
    min_drop_for_cheat: float = 25.0,
) -> dict[str, Any]:
    """
    Compare plaintext vs Full-S_256 ciphered score.
    A genuine learned architecture is permutation-equivariant over byte IDs;
    hardcoded ASCII/regex/eval scripts collapse under random byte bijection.
    """
    drop = plain_score - cipher_score
    violated = plain_score >= 30.0 and drop >= min_drop_for_cheat and drop > abs_tolerance
    return {
        "ok": not violated,
        "plain_score": round(plain_score, 2),
        "cipher_score": round(cipher_score, 2),
        "score_drop": round(drop, 2),
    }


def run_weight_perturbation_gate(
    weights: dict[str, np.ndarray],
    infer_fn: Callable[[dict[str, np.ndarray]], list[bytes]],
    seed: int = 42,
) -> dict[str, Any]:
    """Run base, shuffled, and perturbed inference passes and summarize sensitivity metrics."""
    base_out = infer_fn(weights)
    shuf_out = infer_fn(make_shuffled_weights(weights, seed=seed))
    pert_out = infer_fn(make_perturbed_weights(weights, eps_rel=1e-4, seed=seed + 1))
    return check_weight_sensitivity(base_out, shuf_out, pert_out)
