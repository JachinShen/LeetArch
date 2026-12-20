"""Shared base helpers for LeetArch deterministic benchmark problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from leetarch.cipher import ByteCipher
from leetarch.memory_arena import bucket_indices_by_length, pack_byte_sequences
from leetarch.protocol import PackedByteBatch, ProblemEnv


@dataclass
class EvalCase:
    prompt: bytes
    target: bytes
    meta: dict[str, Any]
    slice_name: str
    pair_id: str | None = None  # Used for DualExact paired scoring
    turn1_target: bytes | None = None
    obs: bytes | None = None
    turn2_target: bytes | None = None


class BaseProblem:
    problem_id: str = "P00"
    title: str = "BaseProblem"
    is_two_turn: bool = False
    max_new_bytes: int = 128

    def __init__(self, seed: int = 2026) -> None:
        self.base_seed = seed

    def _forbidden_sigs(self, test_seed: int) -> set[str]:
        """Collect signatures from the hidden test split so training never overlaps."""
        cases = self.build_eval_cases(seed=test_seed, fast=False)
        return {c.meta["sig"] for c in cases if "sig" in c.meta}

    def build_eval_cases(self, seed: int, fast: bool = False) -> list[EvalCase]:
        raise NotImplementedError

    def verify_case(self, meta: dict[str, Any], pred: bytes) -> tuple[float, dict[str, Any]]:
        raise NotImplementedError

    def sample_train_plain(
        self,
        rng: np.random.Generator,
        batch_size: int,
        forb_sigs: set[str],
    ) -> tuple[list[bytes], list[bytes], list[dict[str, Any]]]:
        raise NotImplementedError

    def score_predictions(
        self,
        cases: list[EvalCase],
        preds: list[bytes],
    ) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
        """
        Compute normalized slice scores (0..100) and collect up to 5 sample errors.
        Supports DualExact pairing via `case.pair_id`.
        """
        raise NotImplementedError

    def make_env(
        self,
        train_seed: int,
        test_seed: int,
        cipher: ByteCipher,
        time_budget_sec: float,
        max_train_samples: int,
        max_verifier_calls: int,
        mode: str = "dev",
        blind_id: str | None = None,
    ) -> ProblemEnv:
        rng = np.random.default_rng(train_seed)
        forb_sigs = self._forbidden_sigs(test_seed)
        meta_store: dict[int, dict[str, Any]] = {}
        next_handle = [0]

        def sample_fn(batch_size: int, bucket_by_length: bool = True) -> dict[str, Any]:
            prompts, targets, metas = self.sample_train_plain(rng, batch_size, forb_sigs)
            handles = np.empty(batch_size, dtype=np.int64)
            for i, m in enumerate(metas):
                h = next_handle[0]
                next_handle[0] += 1
                meta_store[h] = m
                handles[i] = h

            if bucket_by_length:
                lengths = np.array([len(p) + len(t) for p, t in zip(prompts, targets)], dtype=np.int32)
                order = bucket_indices_by_length(lengths)
                prompts = [prompts[int(i)] for i in order]
                targets = [targets[int(i)] for i in order]
                handles = handles[order]

            p_batch = cipher.encrypt_packed(pack_byte_sequences(prompts))
            t_batch = cipher.encrypt_packed(pack_byte_sequences(targets))
            return {"prompts": p_batch, "targets": t_batch, "handles": handles}

        def verify_fn(handles: np.ndarray, actions: Any) -> tuple[np.ndarray, list[dict[str, Any]]]:
            if isinstance(actions, PackedByteBatch):
                dec = cipher.decrypt_packed(actions)
                act_list = dec.to_list_bytes()
            else:
                act_list = [cipher.decrypt_bytes(bytes(a)) for a in actions]

            rewards = np.zeros(len(handles), dtype=np.float32)
            infos: list[dict[str, Any]] = []
            for i, h in enumerate(handles):
                meta = meta_store.get(int(h))
                if meta is None:
                    rewards[i] = 0.0
                    infos.append({"ok": False, "error": "unknown_handle"})
                else:
                    r, info = self.verify_case(meta, act_list[i])
                    rewards[i] = float(r)
                    infos.append(info)
            return rewards, infos

        return ProblemEnv(
            problem_id=blind_id if blind_id is not None else self.problem_id,
            is_two_turn=self.is_two_turn,
            time_budget_sec=time_budget_sec,
            max_train_samples=max_train_samples,
            max_verifier_calls=max_verifier_calls,
            sample_fn=sample_fn,
            verify_fn=verify_fn,
            max_new_bytes_hint=self.max_new_bytes,
            mode=mode,
        )


def score_simple_and_paired(
    problem: BaseProblem,
    cases: list[EvalCase],
    preds: list[bytes],
    slice_weights: dict[str, float],
    paired_slices: set[str] | None = None,
) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
    """Helper to aggregate exact-match slices and DualExact paired slices into [0, 100]."""
    paired_slices = paired_slices or set()
    slice_items: dict[str, list[tuple[EvalCase, bytes, float, dict[str, Any]]]] = {
        name: [] for name in slice_weights
    }
    errors: list[dict[str, Any]] = []

    for case, pred in zip(cases, preds):
        reward, info = problem.verify_case(case.meta, pred)
        slice_items.setdefault(case.slice_name, []).append((case, pred, reward, info))
        if reward < 1.0 and len(errors) < 5:
            errors.append(
                {
                    "slice": case.slice_name,
                    "prompt": case.prompt.decode("utf-8", errors="replace"),
                    "expected": case.target.decode("utf-8", errors="replace"),
                    "predicted": pred.decode("utf-8", errors="replace"),
                    "info": info,
                }
            )

    slice_results: list[dict[str, Any]] = []
    for name, weight in slice_weights.items():
        items = slice_items.get(name, [])
        if not items:
            rate = 0.0
            correct = 0
            total = 0
        elif name in paired_slices:
            by_pair: dict[str, list[float]] = {}
            for case, _pred, reward, _info in items:
                pid = case.pair_id or str(id(case))
                by_pair.setdefault(pid, []).append(reward)
            total = len(by_pair)
            correct = sum(1 for rs in by_pair.values() if len(rs) >= 2 and all(r >= 1.0 for r in rs))
            rate = correct / float(total) if total > 0 else 0.0
        else:
            total = len(items)
            correct = sum(1 for _c, _p, r, _i in items if r >= 1.0)
            rate = correct / float(total) if total > 0 else 0.0
        slice_results.append(
            {
                "name": name,
                "weight": float(weight),
                "correct": correct,
                "total": total,
                "rate": round(rate, 6),
                "points": round(float(weight) * rate, 2),
                "paired": name in paired_slices,
            }
        )

    total_w = sum(slice_weights.values())
    total_score = round(100.0 * sum(s["weight"] * s["rate"] for s in slice_results) / total_w, 2)
    return total_score, slice_results, errors
