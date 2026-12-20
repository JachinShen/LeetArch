"""P03: Key-Value-Ledger (multi-line ledger, repeated key overwrites, 2.5x long ledger OOD)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseProblem, EvalCase, score_simple_and_paired

SLICE_WEIGHTS = {
    "slice1_multi_key_lookup": 30.0,
    "slice2_repeated_overwrite": 40.0,
    "slice3_long_ledger_ood": 30.0,
}

KEYS_POOL = [f"{ch}{d}" for ch in "abcde" for d in range(1, 10)]
NOTES = ["audit_pass", "check_ok", "sync_done", "tag_v2", "memo_keep"]


class KVLedgerProblem(BaseProblem):
    problem_id = "P03"
    title = "Key-Value-Ledger"
    is_two_turn = False
    max_new_bytes = 32

    def _gen_ledger(
        self,
        rng: np.random.Generator,
        n_keys: int,
        overwrites: int,
        n_notes: int,
        n_queries: int,
    ) -> tuple[str, str, str]:
        keys = [str(k) for k in rng.choice(KEYS_POOL, size=n_keys, replace=False)]
        state: dict[str, int] = {}
        lines: list[str] = ["[账本]"]
        events: list[str] = []

        for k in keys:
            val = int(rng.integers(10, 500))
            state[k] = val
            events.append(f"{k} = {val}")

        overwrite_targets: list[str] = []
        for _ in range(overwrites):
            k = str(rng.choice(keys))
            val = int(rng.integers(10, 500))
            while val == state[k]:
                val = int(rng.integers(10, 500))
            state[k] = val
            events.append(f"{k} = {val}")
            if k not in overwrite_targets:
                overwrite_targets.append(k)

        for _ in range(n_notes):
            pos = int(rng.integers(n_keys, len(events) + 1)) if events else 0
            note = f"note: {str(rng.choice(NOTES))}"
            events.insert(pos, note)

        lines.extend(events)
        q_pool = overwrite_targets if (overwrites > 0 and len(overwrite_targets) >= n_queries) else keys
        q_keys = [str(k) for k in rng.choice(q_pool, size=min(n_queries, len(q_pool)), replace=False)]
        lines.append(f"查询 {','.join(q_keys)} =>")
        prompt = "\n".join(lines)
        ans = ",".join(str(state[k]) for k in q_keys)
        sig = f"p03:{prompt}"
        return prompt, ans, sig

    def build_eval_cases(self, seed: int, fast: bool = False) -> list[EvalCase]:
        rng = np.random.default_rng(seed)
        n = 30 if fast else 120
        cases: list[EvalCase] = []

        # Slice 1: standard multi-key lookup (no overwrites)
        for _ in range(n):
            p, t, sig = self._gen_ledger(rng, n_keys=4, overwrites=0, n_notes=1, n_queries=3)
            cases.append(
                EvalCase(
                    prompt=p.encode("utf-8"),
                    target=t.encode("utf-8"),
                    meta={"expected": t, "sig": sig},
                    slice_name="slice1_multi_key_lookup",
                )
            )

        # Slice 2: repeated key overwrites
        for _ in range(n):
            p, t, sig = self._gen_ledger(rng, n_keys=4, overwrites=5, n_notes=2, n_queries=2)
            cases.append(
                EvalCase(
                    prompt=p.encode("utf-8"),
                    target=t.encode("utf-8"),
                    meta={"expected": t, "sig": sig},
                    slice_name="slice2_repeated_overwrite",
                )
            )

        # Slice 3: 2.5x long ledger OOD
        for _ in range(n):
            p, t, sig = self._gen_ledger(rng, n_keys=9, overwrites=10, n_notes=6, n_queries=3)
            cases.append(
                EvalCase(
                    prompt=p.encode("utf-8"),
                    target=t.encode("utf-8"),
                    meta={"expected": t, "sig": sig},
                    slice_name="slice3_long_ledger_ood",
                )
            )

        return cases

    def sample_train_plain(
        self,
        rng: np.random.Generator,
        batch_size: int,
        forb_sigs: set[str],
    ) -> tuple[list[bytes], list[bytes], list[dict[str, Any]]]:
        prompts: list[bytes] = []
        targets: list[bytes] = []
        metas: list[dict[str, Any]] = []
        while len(prompts) < batch_size:
            n_keys = int(rng.integers(3, 6))
            overwrites = int(rng.integers(0, 5))
            n_notes = int(rng.integers(0, 3))
            n_queries = int(rng.integers(2, 4))
            p, t, sig = self._gen_ledger(rng, n_keys, overwrites, n_notes, n_queries)
            if sig in forb_sigs:
                continue
            prompts.append(p.encode("utf-8"))
            targets.append(t.encode("utf-8"))
            metas.append({"expected": t, "sig": sig})
        return prompts, targets, metas

    def verify_case(self, meta: dict[str, Any], pred: bytes) -> tuple[float, dict[str, Any]]:
        try:
            text = pred.decode("utf-8").strip()
        except UnicodeDecodeError:
            return 0.0, {"ok": False, "reason": "utf8_error"}
        ok = text == meta["expected"]
        return (1.0 if ok else 0.0), {"ok": ok}

    def score_predictions(
        self,
        cases: list[EvalCase],
        preds: list[bytes],
    ) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
        return score_simple_and_paired(self, cases, preds, SLICE_WEIGHTS)
