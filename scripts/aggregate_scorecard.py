#!/usr/bin/env python3
"""Aggregate per-problem JSON reports (e.g. from 6-way parallel CI matrix) into a signed scorecard.json."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_scorer():
    """Load leetarch/scorer.py directly (pure stdlib, no numpy required in CI aggregator jobs)."""
    spec = importlib.util.spec_from_file_location("leetarch_scorer_standalone", REPO_ROOT / "leetarch" / "scorer.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_scorer = _load_scorer()
format_summary_line = _scorer.format_summary_line
load_judge_config = _scorer.load_judge_config
sign_scorecard = _scorer.sign_scorecard


def build_markdown_comment(scorecard: dict, meta: dict | None = None) -> str:
    name = (meta or {}).get("name") or scorecard["submission"]
    author = (meta or {}).get("author") or "community"
    arch = (meta or {}).get("architecture") or ""
    lines = [
        f"## LeetArch Blind Judge Scorecard — `{name}`",
        "",
        f"- **Author**: `{author}`" + (f" · **Architecture**: {arch}" if arch else ""),
        f"- **Mode**: `{scorecard['mode']}` · **Status**: **`{scorecard['status']}`**",
        f"- **Total Score**: **`{scorecard['total_score']:.2f} / 100.00`**",
        f"- **Max Params**: `{scorecard['max_params_used']:,} / {scorecard['max_params_limit']:,}` ({100.0 * scorecard['max_params_used'] / scorecard['max_params_limit']:.1f}%)",
        f"- **Total CPU Time**: `{scorecard['total_cpu_sec']:.2f}s` (standardized `ubuntu-latest` 2-vCPU)",
        f"- **SHA-256**: `{scorecard['sha256']}`",
        "",
        "| Problem | Title | Status | Score | Params | Train CPU | Infer CPU |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: |",
    ]
    for pid in sorted(scorecard["problems"].keys()):
        p = scorecard["problems"][pid]
        lines.append(
            f"| **{pid}** | {p.get('title', '')} | `{p.get('status', 'RE')}` | "
            f"**{float(p.get('score', 0.0)):.2f}** | {int(p.get('params_used', 0)):,} | "
            f"{float(p.get('train_cpu_sec', 0.0)):.2f}s | {float(p.get('infer_cpu_sec', 0.0)):.2f}s |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate parallel problem reports into scorecard.json")
    parser.add_argument("--reports-dir", required=True, help="Directory containing P01.json..P06.json")
    parser.add_argument("--solution", required=True, help="Solution file path")
    parser.add_argument("--meta", default=None, help="Optional meta.json path")
    parser.add_argument("--mode", default="submit", help="Evaluation mode (submit or submit-fast)")
    parser.add_argument("--output", default="scorecard.json", help="Output scorecard JSON path")
    parser.add_argument("--markdown-out", default=None, help="Optional Markdown summary path for PR comment")
    args = parser.parse_args()

    config = load_judge_config()
    reports_dir = Path(args.reports_dir)
    problem_reports: dict[str, dict] = {}
    for p in sorted(reports_dir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        pid = data.get("problem_id") or p.stem
        problem_reports[pid] = data

    if not problem_reports:
        raise SystemExit(f"No problem reports found in {reports_dir}")

    meta = None
    if args.meta and Path(args.meta).exists():
        meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))

    scorecard = sign_scorecard(
        problem_reports=problem_reports,
        config=config,
        solution_path=args.solution,
        mode=args.mode,
        submission_name=(meta or {}).get("name") or Path(args.solution).stem,
    )
    if meta:
        scorecard["meta"] = meta

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.markdown_out:
        Path(args.markdown_out).write_text(build_markdown_comment(scorecard, meta), encoding="utf-8")

    print(format_summary_line(scorecard))
    return 0 if scorecard["status"] == "AC" else 1


if __name__ == "__main__":
    raise SystemExit(main())
