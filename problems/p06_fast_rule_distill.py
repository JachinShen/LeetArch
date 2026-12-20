"""P06: Fast-Rule-Distill (zero-shot rule following, unseen API copy, 100-step bare self-distillation)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from leetarch.cipher import ByteCipher
from leetarch.memory_arena import bucket_indices_by_length, pack_byte_sequences
from leetarch.protocol import ProblemEnv, QuotaExceeded

from .base import BaseProblem, EvalCase, score_simple_and_paired

SLICE_WEIGHTS = {
    "slice1_rule_flip_dual": 35.0,
    "slice2_unseen_api_copy": 30.0,
    "slice3_distill_retention": 35.0,
}

TRAIN_FUNCS = ["route_msg", "dispatch_job", "send_pkt", "forward_ev"]
TRAIN_KEYS = ["dst", "trg", "node", "ep"]
TRAIN_ROUTES = ["alpha", "beta", "gamma", "delta"]

TEST_UNSEEN_FUNCS = ["xfer_v9", "relay_qx", "pipe_zm", "emit_k7"]
TEST_UNSEEN_KEYS = ["hop", "tgt", "sink", "addr"]
TEST_UNSEEN_ROUTES = ["onyx", "iris", "jade", "zinc"]


def _format_rule_header(fn_name: str, key_name: str, thresh: int, high_route: str, low_route: str) -> str:
    return f"CFG:\nfn={fn_name}\nkey={key_name}\nth={thresh}\nhi={high_route}\nlo={low_route}\n---\n"


def _expected_call(fn_name: str, key_name: str, thresh: int, high_route: str, low_route: str, val: int) -> str:
    route = high_route if val >= thresh else low_route
    return json.dumps({"fn": fn_name, key_name: route}, separators=(",", ":"))


class FastRuleDistillProblem(BaseProblem):
    problem_id = "P06"
    title = "Fast-Rule-Distill"
    is_two_turn = False
    max_new_bytes = 64

    def _build_case(
        self,
        fn_name: str,
        key_name: str,
        thresh: int,
        high_route: str,
        low_route: str,
        val: int,
        slice_name: str,
        include_header: bool = True,
        pair_id: str | None = None,
    ) -> EvalCase:
        hdr = _format_rule_header(fn_name, key_name, thresh, high_route, low_route) if include_header else ""
        prompt = f"{hdr}REQ val={val}\nOUT: "
        target = _expected_call(fn_name, key_name, thresh, high_route, low_route, val)
        meta = {
            "expected": target,
            "expected_obj": json.loads(target),
            "sig": f"p06:{fn_name}:{key_name}:{thresh}:{high_route}:{low_route}:{val}:{include_header}",
        }
        return EvalCase(
            prompt=prompt.encode("utf-8"),
            target=target.encode("utf-8"),
            meta=meta,
            slice_name=slice_name,
            pair_id=pair_id,
        )

    def build_eval_cases(self, seed: int, fast: bool = False) -> list[EvalCase]:
        rng = np.random.default_rng(seed)
        npairs = 15 if fast else 50
        n2 = 25 if fast else 100
        n3 = 30 if fast else 120
        cases: list[EvalCase] = []

        # Slice 1: RuleFlip DualExact (opposite rules on same request value)
        for idx in range(npairs):
            fn = str(rng.choice(TRAIN_FUNCS))
            key = str(rng.choice(TRAIN_KEYS))
            r1, r2 = [str(x) for x in rng.choice(TRAIN_ROUTES, size=2, replace=False)]
            th = int(rng.integers(20, 80))
            val = int(rng.integers(1, 100))
            pid = f"p06_pair_{idx}"
            cases.append(self._build_case(fn, key, th, r1, r2, val, "slice1_rule_flip_dual", True, pid))
            cases.append(self._build_case(fn, key, th, r2, r1, val, "slice1_rule_flip_dual", True, pid))

        # Slice 2: Zero-shot unseen API vocabulary copy
        for _ in range(n2):
            fn = str(rng.choice(TEST_UNSEEN_FUNCS))
            key = str(rng.choice(TEST_UNSEEN_KEYS))
            r1, r2 = [str(x) for x in rng.choice(TEST_UNSEEN_ROUTES, size=2, replace=False)]
            th = int(rng.integers(20, 80))
            val = int(rng.integers(1, 100))
            cases.append(self._build_case(fn, key, th, r1, r2, val, "slice2_unseen_api_copy", True))

        # Slice 3: Bare request distillation retention (target fixed rule C*)
        c_star = ("xfer_v9", "tgt", 50, "jade", "onyx")
        for _ in range(n3):
            val = int(rng.integers(1, 100))
            cases.append(
                self._build_case(*c_star, val, "slice3_distill_retention", include_header=False)
            )

        return cases

    def sample_train_plain(
        self,
        rng: np.random.Generator,
        batch_size: int,
        forb_sigs: set[str],
    ) -> tuple[list[bytes], list[bytes], list[dict[str, Any]]]:
        prompts, targets, metas = [], [], []
        while len(prompts) < batch_size:
            fn = str(rng.choice(TRAIN_FUNCS))
            key = str(rng.choice(TRAIN_KEYS))
            r1, r2 = [str(x) for x in rng.choice(TRAIN_ROUTES, size=2, replace=False)]
            th = int(rng.integers(20, 80))
            val = int(rng.integers(1, 100))
            c = self._build_case(fn, key, th, r1, r2, val, "train", include_header=True)
            if c.meta["sig"] in forb_sigs:
                continue
            prompts.append(c.prompt)
            targets.append(c.target)
            metas.append(c.meta)
        return prompts, targets, metas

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
        env = super().make_env(
            train_seed=train_seed,
            test_seed=test_seed,
            cipher=cipher,
            time_budget_sec=time_budget_sec,
            max_train_samples=max_train_samples,
            max_verifier_calls=max_verifier_calls,
            mode=mode,
            blind_id=blind_id,
        )
        d_rng = np.random.default_rng(train_seed + 9999)
        bare_quota = 2400
        bare_used = [0]
        c_star_hdr = _format_rule_header("xfer_v9", "tgt", 50, "jade", "onyx").encode("utf-8")

        def distill_task_fn() -> dict[str, Any]:
            def sample_bare_packed(batch_size: int):
                if bare_used[0] + batch_size > bare_quota:
                    raise QuotaExceeded(f"Distill bare quota exceeded: {bare_used[0] + batch_size} > {bare_quota}")
                bare_used[0] += batch_size
                seqs = [f"REQ val={int(d_rng.integers(1, 100))}\nOUT: ".encode("utf-8") for _ in range(batch_size)]
                lengths = np.array([len(s) for s in seqs], dtype=np.int32)
                order = bucket_indices_by_length(lengths)
                seqs = [seqs[int(k)] for k in order]
                return cipher.encrypt_packed(pack_byte_sequences(seqs))

            enc_hdr = cipher.encrypt_array(np.frombuffer(c_star_hdr, dtype=np.uint8))
            return {
                "rule_prefix": enc_hdr,
                "max_bare_samples": bare_quota,
                "sample_bare_packed": sample_bare_packed,
            }

        env._distill_task_fn = distill_task_fn
        return env

    def verify_case(self, meta: dict[str, Any], pred: bytes) -> tuple[float, dict[str, Any]]:
        try:
            text = pred.decode("utf-8").strip()
            obj = json.loads(text)
        except Exception:
            return 0.0, {"ok": False, "reason": "invalid_json"}
        ok = obj == meta["expected_obj"]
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
            paired_slices={"slice1_rule_flip_dual"},
        )
