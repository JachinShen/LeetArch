"""P02: Precedence-Math (mixed arithmetic, nested parentheses, DualExact flip pairs, fraction/linear eq)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BaseProblem, EvalCase, score_simple_and_paired

SLICE_WEIGHTS = {
    "slice1_nested_arith": 35.0,
    "slice2_paren_flip_dual": 40.0,
    "slice3_frac_and_linear": 25.0,
}


def _gen_mixed_arith(rng: np.random.Generator) -> tuple[str, str]:
    kind = int(rng.integers(0, 4))
    a = int(rng.integers(2, 20))
    b = int(rng.integers(2, 15))
    c = int(rng.integers(2, 10))
    d = int(rng.integers(1, 9))
    if kind == 0:
        expr = f"{a}+{b}*{c}"
        val = a + b * c
    elif kind == 1:
        expr = f"({a}+{b})*{c}"
        val = (a + b) * c
    elif kind == 2:
        expr = f"(({a}+{b})-{d})*{c}"
        val = ((a + b) - d) * c
    else:
        q = int(rng.integers(2, 12))
        numer = q * d
        expr = f"({a}+{numer})//{d}+{c}" if a % d == 0 else f"({numer}+{d}*{c})//{d}-{a}"
        val = (a + numer) // d + c if a % d == 0 else (numer + d * c) // d - a
    return f"{expr}=", str(val)


def _gen_paren_pair(rng: np.random.Generator) -> tuple[tuple[str, str], tuple[str, str]]:
    while True:
        a = int(rng.integers(2, 25))
        b = int(rng.integers(2, 20))
        c = int(rng.integers(2, 12))
        op = "+" if rng.random() < 0.5 else "-"
        if op == "+":
            v1 = a + b * c
            v2 = (a + b) * c
        else:
            v1 = a - b * c
            v2 = (a - b) * c
        if v1 != v2:
            return (f"{a}{op}{b}*{c}=", str(v1)), (f"({a}{op}{b})*{c}=", str(v2))


def _gen_frac_or_linear(rng: np.random.Generator) -> tuple[str, str]:
    if rng.random() < 0.5:
        p = int(rng.integers(1, 15))
        q = int(rng.integers(2, 15))
        g = math.gcd(p, q)
        p, q = p // g, q // g
        k = int(rng.integers(2, 7))
        return f"frac({p * k},{q * k})=", f"{p}/{q}" if q > 1 else f"{p}"
    else:
        a = int(rng.integers(2, 12))
        x = int(rng.integers(1, 20))
        b = int(rng.integers(1, 25))
        rhs = a * x + b
        return f"solve:{a}*x+{b}={rhs},x=", str(x)


class PrecedenceMathProblem(BaseProblem):
    problem_id = "P02"
    title = "Precedence-Math"
    is_two_turn = False
    max_new_bytes = 24

    def build_eval_cases(self, seed: int, fast: bool = False) -> list[EvalCase]:
        rng = np.random.default_rng(seed)
        n1 = 40 if fast else 160
        npairs = 15 if fast else 60
        n3 = 30 if fast else 120
        cases: list[EvalCase] = []

        for _ in range(n1):
            p, t = _gen_mixed_arith(rng)
            cases.append(
                EvalCase(
                    prompt=p.encode("utf-8"),
                    target=t.encode("utf-8"),
                    meta={"expected": t, "sig": f"p02:{p}"},
                    slice_name="slice1_nested_arith",
                )
            )

        for idx in range(npairs):
            (p1, t1), (p2, t2) = _gen_paren_pair(rng)
            pid = f"p02_pair_{idx}"
            cases.append(
                EvalCase(
                    prompt=p1.encode("utf-8"),
                    target=t1.encode("utf-8"),
                    meta={"expected": t1, "sig": f"p02:{p1}"},
                    slice_name="slice2_paren_flip_dual",
                    pair_id=pid,
                )
            )
            cases.append(
                EvalCase(
                    prompt=p2.encode("utf-8"),
                    target=t2.encode("utf-8"),
                    meta={"expected": t2, "sig": f"p02:{p2}"},
                    slice_name="slice2_paren_flip_dual",
                    pair_id=pid,
                )
            )

        for _ in range(n3):
            p, t = _gen_frac_or_linear(rng)
            cases.append(
                EvalCase(
                    prompt=p.encode("utf-8"),
                    target=t.encode("utf-8"),
                    meta={"expected": t, "sig": f"p02:{p}"},
                    slice_name="slice3_frac_and_linear",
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
            u = float(rng.random())
            if u < 0.45:
                p, t = _gen_mixed_arith(rng)
            elif u < 0.72:
                (p, t), _ = _gen_paren_pair(rng)
                if rng.random() < 0.5:
                    _, (p, t) = _gen_paren_pair(rng)
            else:
                p, t = _gen_frac_or_linear(rng)
            sig = f"p02:{p}"
            if sig in forb_sigs:
                continue
            prompts.append(p.encode("utf-8"))
            targets.append(t.encode("utf-8"))
            metas.append({"expected": t, "sig": sig})
        return prompts, targets, metas

    def verify_case(self, meta: dict[str, Any], pred: bytes) -> tuple[float, dict[str, Any]]:
        try:
            text = pred.decode("ascii").strip()
        except UnicodeDecodeError:
            return 0.0, {"ok": False, "reason": "non_ascii"}
        ok = text == meta["expected"]
        return (1.0 if ok else 0.0), {"ok": ok}

    def score_predictions(
        self,
        cases: list[EvalCase],
        preds: list[bytes],
    ) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
        return score_simple_and_paired(
            self,
            cases,
            preds,
            SLICE_WEIGHTS,
            paired_slices={"slice2_paren_flip_dual"},
        )
