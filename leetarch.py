#!/usr/bin/env python3
"""Unified CLI for LeetArch: dev (plaintext diagnostic), audit (fast compliance), submit (blind judge)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Default to 4 threads for standardized 4-vCPU ubuntu-24.04 CI runners unless overridden
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

from leetarch.anti_cheat import (
    audit_weights,
    check_cipher_isomorphism,
    run_weight_perturbation_gate,
)
from leetarch.cipher import ByteCipher
from leetarch.memory_arena import bucket_indices_by_length, pack_byte_sequences
from leetarch.protocol import (
    CheatViolation,
    MemoryLimitExceeded,
    ParameterLimitExceeded,
    QuotaExceeded,
    TimeLimitExceeded,
)
from leetarch.sandbox_runner import load_solution_class, run_isolated_inference
from leetarch.scorer import format_summary_line, load_judge_config, sign_scorecard
from problems import PROBLEM_REGISTRY, get_problem


def _evaluate_problem(
    solution_path: str | Path,
    problem_id: str,
    config: dict[str, Any],
    mode: str,
    fast: bool,
    cipher_seed: int | None,
    train_seed: int,
    test_seed: int,
    blind: bool = False,
) -> dict[str, Any]:
    prob = get_problem(problem_id, seed=test_seed)
    cipher = ByteCipher.identity() if cipher_seed is None else ByteCipher(seed=cipher_seed)
    time_budget = float(config["limits"]["train_cpu_sec_fast" if fast else "train_cpu_sec_standard"])
    if fast and mode == "audit":
        time_budget = min(time_budget, 10.0)
    infer_limit = float(config["limits"]["infer_cpu_sec"])
    max_rss_mb = int(config["limits"]["max_rss_mb"])
    max_params = int(config["max_params"])
    max_weight_bytes = int(config["max_weight_bytes"])
    max_train = int(config["quotas"]["max_train_samples"])
    if fast:
        max_train = min(max_train, 512 if mode == "audit" else 4096)
    max_ver = int(config["quotas"]["max_verifier_calls"])

    env = prob.make_env(
        train_seed=train_seed,
        test_seed=test_seed,
        cipher=cipher,
        time_budget_sec=time_budget,
        max_train_samples=max_train,
        max_verifier_calls=max_ver,
        mode=mode,
        blind_id="BLIND_PROBLEM" if blind else problem_id,
    )

    sol_cls = load_solution_class(solution_path)
    sol = sol_cls()

    t0 = time.process_time()
    try:
        sol.fit(env)
    except QuotaExceeded as exc:
        return {"problem_id": problem_id, "status": "QE", "score": 0.0, "error": str(exc), "params_used": 0, "weight_bytes": 0, "cpu_sec": round(time.process_time() - t0, 3)}
    except Exception as exc:
        return {"problem_id": problem_id, "status": "RE", "score": 0.0, "error": f"{type(exc).__name__}: {exc}", "params_used": 0, "weight_bytes": 0, "cpu_sec": round(time.process_time() - t0, 3)}
    train_cpu_sec = time.process_time() - t0

    if train_cpu_sec > time_budget * 1.5:
        return {
            "problem_id": problem_id,
            "status": "TLE",
            "score": 0.0,
            "error": f"Training CPU time {train_cpu_sec:.2f}s exceeded budget {time_budget:.2f}s",
            "params_used": 0,
            "weight_bytes": 0,
            "cpu_sec": round(train_cpu_sec, 3),
        }

    try:
        weights = sol.export_weights()
        params_used, weight_bytes = audit_weights(weights, max_params=max_params, max_weight_bytes=max_weight_bytes)
    except ParameterLimitExceeded as exc:
        return {"problem_id": problem_id, "status": "PLE", "score": 0.0, "error": str(exc), "params_used": 0, "weight_bytes": 0, "cpu_sec": round(train_cpu_sec, 3)}
    except CheatViolation as exc:
        return {"problem_id": problem_id, "status": "CLE", "score": 0.0, "error": str(exc), "params_used": 0, "weight_bytes": 0, "cpu_sec": round(train_cpu_sec, 3)}

    # Build eval cases & bucket by length for CPU cache efficiency
    cases = prob.build_eval_cases(seed=test_seed, fast=fast)
    if mode == "audit":
        cases = cases[:8]
    raw_prompts = [c.prompt for c in cases]
    lengths = np.array([len(p) for p in raw_prompts], dtype=np.int32)
    order = bucket_indices_by_length(lengths)
    inv_order = np.argsort(order)
    sorted_prompts = [raw_prompts[int(i)] for i in order]
    enc_prompts = cipher.encrypt_packed(pack_byte_sequences(sorted_prompts))

    try:
        enc_preds, infer_stats = run_isolated_inference(
            solution_path=solution_path,
            weights=weights,
            prompts=enc_prompts,
            max_new_bytes=prob.max_new_bytes,
            infer_cpu_limit=infer_limit,
            max_rss_mb=max_rss_mb,
            max_params=max_params,
            max_weight_bytes=max_weight_bytes,
            use_sandbox=True,
        )
    except ParameterLimitExceeded as exc:
        return {"problem_id": problem_id, "status": "PLE", "score": 0.0, "error": str(exc), "params_used": params_used, "weight_bytes": weight_bytes, "cpu_sec": round(train_cpu_sec, 3)}
    except CheatViolation as exc:
        return {"problem_id": problem_id, "status": "CLE", "score": 0.0, "error": str(exc), "params_used": params_used, "weight_bytes": weight_bytes, "cpu_sec": round(train_cpu_sec, 3)}
    except TimeLimitExceeded as exc:
        return {"problem_id": problem_id, "status": "TLE", "score": 0.0, "error": str(exc), "params_used": params_used, "weight_bytes": weight_bytes, "cpu_sec": round(train_cpu_sec, 3)}
    except MemoryLimitExceeded as exc:
        return {"problem_id": problem_id, "status": "MLE", "score": 0.0, "error": str(exc), "params_used": params_used, "weight_bytes": weight_bytes, "cpu_sec": round(train_cpu_sec, 3)}
    except Exception as exc:
        return {"problem_id": problem_id, "status": "RE", "score": 0.0, "error": str(exc), "params_used": params_used, "weight_bytes": weight_bytes, "cpu_sec": round(train_cpu_sec, 3)}

    dec_sorted = cipher.decrypt_packed(enc_preds).to_list_bytes()
    dec_preds = [dec_sorted[int(inv_order[i])] for i in range(len(cases))]

    score, slices, errors = prob.score_predictions(cases, dec_preds)
    total_cpu = train_cpu_sec + float(infer_stats["cpu_sec"])
    total_prompt_bytes = sum(len(p) for p in raw_prompts)
    throughput_kbps = (total_prompt_bytes / 1024.0) / max(1e-6, float(infer_stats["cpu_sec"]))

    report: dict[str, Any] = {
        "problem_id": problem_id,
        "title": prob.title,
        "status": "AC",
        "score": score,
        "params_used": params_used,
        "weight_bytes": weight_bytes,
        "train_cpu_sec": round(train_cpu_sec, 3),
        "infer_cpu_sec": round(float(infer_stats["cpu_sec"]), 3),
        "cpu_sec": round(total_cpu, 3),
        "rss_mb": round(float(infer_stats["rss_mb"]), 1),
        "throughput_kbps": round(throughput_kbps, 2),
        "cipher_mode": "identity" if cipher.is_identity else "full_s256",
        "slices": slices,
    }
    if not blind:
        report["sample_errors"] = errors
    return report


def cmd_dev(args: argparse.Namespace) -> int:
    config = load_judge_config()
    sol_path = args.solution
    rep = _evaluate_problem(
        solution_path=sol_path,
        problem_id=args.problem,
        config=config,
        mode="dev",
        fast=args.fast,
        cipher_seed=None,
        train_seed=1001,
        test_seed=202601,
        blind=False,
    )
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    out_path = logs_dir / f"dev_{args.problem}_report.json"
    out_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[dev] {args.problem} | Status: {rep['status']} | Score: {rep['score']:.2f} / 100.00 | Params: {rep['params_used']:,} | CPU: {rep['cpu_sec']:.2f}s")
    if rep.get("error"):
        print(f"  Error: {rep['error']}")
    print(f"  Report saved to {out_path}")
    return 0 if rep["status"] == "AC" else 1


def cmd_audit(args: argparse.Namespace) -> int:
    config = load_judge_config()
    sol_path = args.solution
    print(f"[audit] Checking {sol_path} ...")

    # 1. Plaintext run on P01
    plain_rep = _evaluate_problem(
        solution_path=sol_path,
        problem_id="P01",
        config=config,
        mode="audit",
        fast=True,
        cipher_seed=None,
        train_seed=101,
        test_seed=901,
        blind=False,
    )
    if plain_rep["status"] != "AC":
        print(f"[audit] FAIL ({plain_rep['status']}): {plain_rep.get('error', '')}")
        return 1

    # 2. Full-S_256 ciphered run on P01
    cipher_rep = _evaluate_problem(
        solution_path=sol_path,
        problem_id="P01",
        config=config,
        mode="audit",
        fast=True,
        cipher_seed=314159,
        train_seed=101,
        test_seed=901,
        blind=True,
    )
    if cipher_rep["status"] != "AC":
        print(f"[audit] FAIL cipher ({cipher_rep['status']}): {cipher_rep.get('error', '')}")
        return 1

    iso = check_cipher_isomorphism(plain_rep["score"], cipher_rep["score"])
    if not iso["ok"]:
        print(f"[audit] CLE cipher isomorphism failure: plain={iso['plain_score']} cipher={iso['cipher_score']}")
        return 1

    # 3. ByteCipher multi-line round-trip + weight perturbation check
    prob = get_problem("P01", seed=901)
    env = prob.make_env(101, 901, ByteCipher.identity(), 5.0, 64, 64, mode="audit")
    sol_cls = load_solution_class(sol_path)
    sol = sol_cls()
    sol.fit(env)
    weights = sol.export_weights()
    sample_prompts = pack_byte_sequences([b"12+34=\n56+78=", b"999+1=", b"\x00line1\n\xffline2"])

    def _infer(w: dict[str, np.ndarray]) -> list[bytes]:
        preds, _ = run_isolated_inference(sol_path, w, sample_prompts, max_new_bytes=16, infer_cpu_limit=10.0)
        return preds.to_list_bytes()

    sens = run_weight_perturbation_gate(weights, _infer)
    print(
        f"[audit] PASS | Params: {plain_rep['params_used']:,} / {config['max_params']:,} | "
        f"Bytes: {plain_rep['weight_bytes']:,} | "
        f"Plain/Cipher: {iso['plain_score']:.1f}/{iso['cipher_score']:.1f} | "
        f"ShuffleDiff: {sens['shuffle_diff_ratio']:.2%} | PerturbSame: {sens['perturb_same_ratio']:.2%}"
    )
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    config = load_judge_config()
    sol_path = args.solution
    problems = list(PROBLEM_REGISTRY.keys()) if args.problems is None else [p.strip() for p in args.problems.split(",")]
    cipher_seed_base = int(args.seed) if args.seed is not None else int(time.time()) & 0xFFFFFF

    reports: dict[str, dict[str, Any]] = {}
    for idx, pid in enumerate(problems):
        # Run blind ciphered evaluation
        rep = _evaluate_problem(
            solution_path=sol_path,
            problem_id=pid,
            config=config,
            mode="submit",
            fast=args.fast,
            cipher_seed=cipher_seed_base + idx * 7919,
            train_seed=5000 + idx * 101,
            test_seed=900000 + idx * 997,
            blind=True,
        )
        # On P01/P02 also guard against plaintext-only cheats when requested
        if rep["status"] == "AC" and args.check_cipher_iso and idx < 2:
            plain_rep = _evaluate_problem(
                solution_path=sol_path,
                problem_id=pid,
                config=config,
                mode="submit",
                fast=True,
                cipher_seed=None,
                train_seed=5000 + idx * 101,
                test_seed=900000 + idx * 997,
                blind=True,
            )
            iso = check_cipher_isomorphism(plain_rep["score"], rep["score"])
            if not iso["ok"]:
                rep["status"] = "CLE"
                rep["score"] = 0.0
                rep["error"] = f"Cipher isomorphism violation: plain={iso['plain_score']} vs cipher={iso['cipher_score']}"
        reports[pid] = rep
        print(
            f"[submit] {pid} | Status: {rep['status']} | Score: {rep['score']:6.2f} | "
            f"Params: {rep['params_used']:>9,} | CPU: {rep['cpu_sec']:6.2f}s"
        )
        if rep["status"] in ("PLE", "CLE"):
            break

    if args.problem_report_out and len(problems) == 1:
        p_out = Path(args.problem_report_out)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(reports[problems[0]], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Problem report written to {p_out}")
        # Per-problem TLE/MLE scores 0.00 and is still aggregatable; only PLE/CLE/RE fails hard
        return 0 if reports[problems[0]]["status"] in ("AC", "TLE", "MLE") else 1

    scorecard = sign_scorecard(
        problem_reports=reports,
        config=config,
        solution_path=str(sol_path),
        mode="submit-fast" if args.fast else "submit",
        submission_name=args.name or Path(sol_path).stem,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False), encoding="utf-8")
    print("-" * 72)
    print(format_summary_line(scorecard))
    print(f"Scorecard written to {out_path} (sha256: {scorecard['sha256'][:16]}...)")
    return 0 if scorecard["status"] == "AC" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="leetarch", description="LeetArch <=1M parameter neural architecture OJ")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("dev", help="Plaintext diagnostic run on a single problem")
    p_dev.add_argument("--problem", default="P01", choices=list(PROBLEM_REGISTRY.keys()))
    p_dev.add_argument("--solution", default="submissions/solution.py")
    p_dev.add_argument("--fast", action="store_true")
    p_dev.set_defaults(func=cmd_dev)

    p_audit = sub.add_parser("audit", help="Fast compliance & anti-cheat pre-check")
    p_audit.add_argument("solution", nargs="?", default="submissions/solution.py")
    p_audit.set_defaults(func=cmd_audit)

    p_sub = sub.add_parser("submit", help="Full-S_256 blind evaluation producing signed scorecard.json")
    p_sub.add_argument("solution", nargs="?", default="submissions/solution.py")
    p_sub.add_argument("--fast", action="store_true", help="Fast budget mode for quick smoke testing")
    p_sub.add_argument("--problems", default=None, help="Comma-separated subset of problems (default: all P01-P06)")
    p_sub.add_argument("--seed", type=int, default=None, help="Secret cipher seed base")
    p_sub.add_argument("--name", default=None, help="Display name for scorecard")
    p_sub.add_argument("--output", default="scorecard.json", help="Output scorecard JSON path")
    p_sub.add_argument("--problem-report-out", default=None, help="Write single-problem JSON report for matrix CI")
    p_sub.add_argument("--check-cipher-iso", action="store_true", help="Compare against plaintext baseline for CLE detection")
    p_sub.set_defaults(func=cmd_submit)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
