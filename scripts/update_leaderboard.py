#!/usr/bin/env python3
"""Upsert a verified scorecard.json into leaderboard/leaderboard.json and sync docs/leaderboard.json."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Update official LeetArch leaderboard JSON")
    parser.add_argument("--scorecard", required=True, help="Path to signed scorecard.json")
    parser.add_argument("--meta", default=None, help="Optional meta.json path")
    parser.add_argument("--leaderboard", default="leaderboard/leaderboard.json")
    parser.add_argument("--docs-copy", default="docs/leaderboard.json")
    parser.add_argument("--verified-ci", action="store_true", help="Mark as official GitHub Actions CI verified")
    parser.add_argument("--runner", default="ubuntu-24.04 (4-vCPU)", help="Standardized runner label")
    parser.add_argument("--commit", default=None, help="Git commit SHA")
    parser.add_argument("--pr-url", default=None, help="Pull Request or source URL")
    args = parser.parse_args()

    sc = json.loads(Path(args.scorecard).read_text(encoding="utf-8"))
    meta = {}
    if args.meta and Path(args.meta).exists():
        meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    elif isinstance(sc.get("meta"), dict):
        meta = sc["meta"]

    lb_path = Path(args.leaderboard)
    if lb_path.exists():
        board = json.loads(lb_path.read_text(encoding="utf-8"))
    else:
        board = {
            "benchmark_name": "LeetArch",
            "version": sc.get("version", "1.0.0"),
            "max_params_limit": int(sc.get("max_params_limit", 1_000_000)),
            "runner_spec": args.runner,
            "updated_at": "",
            "entries": [],
        }

    entry_id = meta.get("id") or sc.get("submission")
    entry = {
        "id": entry_id,
        "name": meta.get("name") or sc.get("submission"),
        "author": meta.get("author") or "community",
        "architecture": meta.get("architecture") or "",
        "framework": meta.get("framework") or "PyTorch (CPU)",
        "category": meta.get("category") or "community",
        "mode": sc["mode"],
        "verified_ci": bool(args.verified_ci),
        "runner": args.runner,
        "status": sc["status"],
        "total_score": sc["total_score"],
        "problem_scores": sc["problem_scores"],
        "max_params_used": sc["max_params_used"],
        "max_weight_bytes": sc.get("max_weight_bytes", 0),
        "total_cpu_sec": sc["total_cpu_sec"],
        "timestamp": sc["timestamp"],
        "sha256": sc["sha256"],
        "commit": args.commit or "",
        "url": args.pr_url or meta.get("url") or f"https://github.com/JachinShen/LeetArch/blob/main/{sc['solution_path']}",
    }

    entries = [
        e for e in board.get("entries", [])
        if not ((e.get("id") == entry["id"] or e.get("name") == entry["name"]) and e.get("mode") == entry["mode"])
    ]
    entries.append(entry)
    entries.sort(
        key=lambda e: (
            1 if e.get("status") in ("PLE", "CLE") else 0,
            -float(e.get("total_score", 0.0)),
            int(e.get("max_params_used", 10**9)),
            float(e.get("total_cpu_sec", 10**9)),
        )
    )

    board["version"] = sc.get("version", "1.0.0")
    board["runner_spec"] = args.runner
    board["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    board["entries"] = entries

    payload = json.dumps(board, indent=2, ensure_ascii=False) + "\n"
    lb_path.parent.mkdir(parents=True, exist_ok=True)
    lb_path.write_text(payload, encoding="utf-8")

    if args.docs_copy:
        docs_path = Path(args.docs_copy)
        docs_path.parent.mkdir(parents=True, exist_ok=True)
        docs_path.write_text(payload, encoding="utf-8")

    print(f"Updated {lb_path} ({len(entries)} entries): {entry['name']} = {entry['total_score']:.2f} ({entry['mode']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
