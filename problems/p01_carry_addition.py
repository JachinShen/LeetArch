"""P01: Carry-Addition (big-endian natural addition, carry avalanche, multi-line stream, 4-digit OOD)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseProblem, EvalCase, score_simple_and_paired

SLICE_WEIGHTS = {
    "slice1_id_1to3d": 25.0,
    "slice2_carry_avalanche": 30.0,
    "slice3_multiline_history": 25.0,
    "slice4_ood_4digit": 20.0,
}


def _gen_carry_avalanche(rng: np.random.Generator) -> tuple[int, int]:
    """Generate a 3-digit addition guaranteed to have >=2 consecutive carries."""
    for _ in range(100):
        a = int(rng.integers(100, 1000))
        b = int(rng.integers(10, 1000))
        carries = 0
        max_consec = 0
        c = 0
        x, y = a, b
        while x > 0 or y > 0:
            s = (x % 10) + (y % 10) + c
            if s >= 10:
                c = 1
                carries += 1
                max_consec = max(max_consec, carries)
            else:
                c = 0
                carries = 0
            x //= 10
            y //= 10
        if max_consec >= 2:
            return a, b
    return 697, 305


class CarryAdditionProblem(BaseProblem):
    problem_id = "P01"
    title = "Carry-Addition"
    is_two_turn = False
    max_new_bytes = 16

    def _make_single(self, a: int, b: int, prefix: str = "") -> tuple[bytes, bytes, dict[str, Any]]:
        prompt_str = f"{prefix}{a}+{b}="
        ans = str(a + b)
        meta = {"a": a, "b": b, "expected": ans, "sig": f"p01:{a}+{b}"}
        return prompt_str.encode("utf-8"), ans.encode("utf-8"), meta

    def build_eval_cases(self, seed: int, fast: bool = False) -> list[EvalCase]:
        rng = np.random.default_rng(seed)
        n = 25 if fast else 100
        cases: list[EvalCase] = []

        # Slice 1: ID 1-3 digit unequal lengths
        for _ in range(n):
            da = int(rng.integers(1, 4))
            db = int(rng.integers(1, 4))
            a = int(rng.integers(0 if da == 1 else 10 ** (da - 1), 10**da))
            b = int(rng.integers(0 if db == 1 else 10 ** (db - 1), 10**db))
            p, t, m = self._make_single(a, b)
            cases.append(EvalCase(prompt=p, target=t, meta=m, slice_name="slice1_id_1to3d"))

        # Slice 2: Carry avalanche (at least 2 consecutive carries)
        for _ in range(n):
            a, b = _gen_carry_avalanche(rng)
            p, t, m = self._make_single(a, b)
            cases.append(EvalCase(prompt=p, target=t, meta=m, slice_name="slice2_carry_avalanche"))

        # Slice 3: Multi-line history distractor stream
        for _ in range(n):
            h1a, h1b = int(rng.integers(1, 1000)), int(rng.integers(1, 1000))
            h2a, h2b = int(rng.integers(1, 1000)), int(rng.integers(1, 1000))
            a, b = int(rng.integers(1, 1000)), int(rng.integers(1, 1000))
            prefix = f"{h1a}+{h1b}={h1a + h1b}\n{h2a}+{h2b}={h2a + h2b}\n"
            p, t, m = self._make_single(a, b, prefix=prefix)
            cases.append(EvalCase(prompt=p, target=t, meta=m, slice_name="slice3_multiline_history"))

        # Slice 4: Zero-shot 4-digit OOD extrapolation
        for _ in range(n):
            a = int(rng.integers(1000, 10000))
            b = int(rng.integers(1000, 10000))
            p, t, m = self._make_single(a, b)
            cases.append(EvalCase(prompt=p, target=t, meta=m, slice_name="slice4_ood_4digit"))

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
            mode = float(rng.random())
            prefix = ""
            if mode < 0.25:
                a, b = _gen_carry_avalanche(rng)
            else:
                da = int(rng.integers(1, 4))
                db = int(rng.integers(1, 4))
                a = int(rng.integers(0 if da == 1 else 10 ** (da - 1), 10**da))
                b = int(rng.integers(0 if db == 1 else 10 ** (db - 1), 10**db))
            if mode >= 0.70:
                lines = int(rng.integers(1, 3))
                parts = []
                for _ in range(lines):
                    ha = int(rng.integers(1, 1000))
                    hb = int(rng.integers(1, 1000))
                    parts.append(f"{ha}+{hb}={ha + hb}\n")
                prefix = "".join(parts)
            p, t, m = self._make_single(a, b, prefix=prefix)
            if m["sig"] in forb_sigs:
                continue
            prompts.append(p)
            targets.append(t)
            metas.append(m)
        return prompts, targets, metas

    def verify_case(self, meta: dict[str, Any], pred: bytes) -> tuple[float, dict[str, Any]]:
        try:
            text = pred.decode("ascii").strip()
        except UnicodeDecodeError:
            return 0.0, {"ok": False, "reason": "non_ascii"}
        if not text or not text.isdigit():
            return 0.0, {"ok": False, "reason": "not_digits"}
        if len(text) > 1 and text.startswith("0"):
            return 0.0, {"ok": False, "reason": "leading_zero"}
        expected = meta["a"] + meta["b"]
        ok = int(text) == expected
        return (1.0 if ok else 0.0), {"ok": ok}

    def score_predictions(
        self,
        cases: list[EvalCase],
        preds: list[bytes],
    ) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
        return score_simple_and_paired(self, cases, preds, SLICE_WEIGHTS)
