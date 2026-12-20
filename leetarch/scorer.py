"""100-point normalized weighted scoring and SHA-256 signed scorecard generation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "judge_config.json"


def load_judge_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_weighted_total(
    problem_scores: dict[str, float],
    problem_weights: dict[str, float],
) -> float:
    """
    Compute normalized weighted average in [0.00, 100.00].
    S_total = round(sum(w_k / sum(w) * S_k), 2).
    """
    active = {k: float(v) for k, v in problem_weights.items() if k in problem_scores}
    if not active:
        raise ValueError("No overlapping problem IDs between scores and weights")
    for k, w in active.items():
        if w < 0:
            raise ValueError(f"Weight for {k} must be non-negative, got {w}")
    total_w = sum(active.values())
    if total_w <= 0:
        raise ValueError("Sum of problem weights must be strictly positive")
    raw = sum((w / total_w) * max(0.0, min(100.0, float(problem_scores[k]))) for k, w in active.items())
    return round(raw, 2)


def aggregate_slices(slice_results: list[dict[str, Any]]) -> float:
    """Aggregate orthogonal slice scores (each with 'weight' and 'rate' in [0, 1]) to [0, 100]."""
    total_weight = sum(float(s["weight"]) for s in slice_results)
    if total_weight <= 0:
        return 0.0
    score = sum(float(s["weight"]) * max(0.0, min(1.0, float(s["rate"]))) for s in slice_results)
    return round(100.0 * score / total_weight, 2)


def compute_sha256(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def sign_scorecard(
    problem_reports: dict[str, dict[str, Any]],
    config: dict[str, Any],
    solution_path: str,
    mode: str,
    submission_name: str | None = None,
) -> dict[str, Any]:
    """Build a signed scorecard.json dict from per-problem evaluation reports."""
    weights = config["problem_weights"]
    statuses = [r.get("status", "RE") for r in problem_reports.values()]

    # Invalid entire submission if any PLE or CLE occurred
    if "PLE" in statuses:
        overall_status = "PLE"
    elif "CLE" in statuses:
        overall_status = "CLE"
    elif all(s == "AC" for s in statuses):
        overall_status = "AC"
    elif "TLE" in statuses:
        overall_status = "TLE"
    elif "MLE" in statuses:
        overall_status = "MLE"
    else:
        overall_status = statuses[0] if statuses else "RE"

    problem_scores = {}
    for pid, rep in problem_reports.items():
        if rep.get("status") in ("TLE", "MLE", "RE", "QE"):
            problem_scores[pid] = 0.0
        else:
            problem_scores[pid] = round(float(rep.get("score", 0.0)), 2)

    if overall_status in ("PLE", "CLE"):
        total_score = 0.0
    else:
        total_score = compute_weighted_total(problem_scores, weights)

    max_params_used = max((int(r.get("params_used", 0)) for r in problem_reports.values()), default=0)
    max_weight_bytes = max((int(r.get("weight_bytes", 0)) for r in problem_reports.values()), default=0)
    total_cpu_sec = round(sum(float(r.get("cpu_sec", 0.0)) for r in problem_reports.values()), 3)

    body = {
        "benchmark_name": config.get("benchmark_name", "LeetArch"),
        "version": config.get("version", "1.0.0"),
        "mode": mode,
        "submission": submission_name or Path(solution_path).stem,
        "solution_path": solution_path,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": overall_status,
        "total_score": total_score,
        "max_params_used": max_params_used,
        "max_params_limit": int(config.get("max_params", 1_000_000)),
        "max_weight_bytes": max_weight_bytes,
        "total_cpu_sec": total_cpu_sec,
        "problem_weights": {k: float(v) for k, v in weights.items()},
        "problem_scores": problem_scores,
        "problems": problem_reports,
    }
    body["sha256"] = compute_sha256(body)
    return body


def format_summary_line(scorecard: dict[str, Any]) -> str:
    params = scorecard["max_params_used"]
    limit = scorecard["max_params_limit"]
    pct = 100.0 * params / limit if limit > 0 else 0.0
    return (
        f"LeetArch Score: {scorecard['total_score']:.2f} / 100.00 | "
        f"Params: {params:,} / {limit:,} ({pct:.1f}%) | "
        f"CPU Time: {scorecard['total_cpu_sec']:.2f}s | "
        f"Status: {scorecard['status']}"
    )
