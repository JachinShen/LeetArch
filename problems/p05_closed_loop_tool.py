"""P05: Closed-Loop-Tool (two-turn sandbox interaction & counterfactual dual observation)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from leetarch.cipher import ByteCipher
from leetarch.memory_arena import bucket_indices_by_length, pack_byte_sequences
from leetarch.protocol import PackedByteBatch, ProblemEnv

from .base import BaseProblem, EvalCase, score_simple_and_paired

SLICE_WEIGHTS = {
    "slice1_two_turn_e2e": 40.0,
    "slice2_counterfactual_dual": 40.0,
    "slice3_long_prefix_ood": 20.0,
}


def _make_turn2_action(item: str, qty: int, avail: int) -> str:
    if avail >= qty:
        obj = {"tool": "confirm", "item": item, "qty": qty}
    else:
        obj = {"tool": "restock", "item": item, "qty": qty - avail}
    return json.dumps(obj, separators=(",", ":"))


class ClosedLoopToolProblem(BaseProblem):
    problem_id = "P05"
    title = "Closed-Loop-Tool"
    is_two_turn = True
    max_new_bytes = 96

    def _build_case(
        self,
        item: str,
        qty: int,
        avail: int,
        slice_name: str,
        pair_id: str | None = None,
        prefix: str = "",
    ) -> EvalCase:
        p1 = f"{prefix}订单: 订购 {qty} 件 {item}\nACT1: "
        a1 = json.dumps({"tool": "query_stock", "item": item}, separators=(",", ":"))
        obs = f'\nOBS: {{"ok": true, "avail": {avail}}}\nACT2: '
        a2 = _make_turn2_action(item, qty, avail)
        full_prompt = f"{p1}{a1}{obs}"
        meta = {
            "item": item,
            "qty": qty,
            "avail": avail,
            "expected_a1": a1,
            "expected_a2": a2,
            "expected_a2_obj": json.loads(a2),
            "expected": a2,
            "sig": f"p05:{item}:{qty}:{avail}",
        }
        return EvalCase(
            prompt=full_prompt.encode("utf-8"),
            target=a2.encode("utf-8"),
            meta=meta,
            slice_name=slice_name,
            pair_id=pair_id,
            turn1_target=a1.encode("utf-8"),
            obs=obs.encode("utf-8"),
            turn2_target=a2.encode("utf-8"),
        )

    def _sample_item_qty(self, rng: np.random.Generator) -> tuple[str, int]:
        ch = str(rng.choice(list("abcdef")))
        num = int(rng.integers(10, 99))
        qty = int(rng.integers(5, 35))
        return f"{ch}{num}", qty

    def build_eval_cases(self, seed: int, fast: bool = False) -> list[EvalCase]:
        rng = np.random.default_rng(seed)
        n1 = 45 if fast else 180
        npairs = 15 if fast else 60
        n3 = 15 if fast else 60
        cases: list[EvalCase] = []

        for _ in range(n1):
            item, qty = self._sample_item_qty(rng)
            if rng.random() < 0.5:
                avail = int(rng.integers(0, qty))
            else:
                avail = int(rng.integers(qty, qty + 20))
            cases.append(self._build_case(item, qty, avail, "slice1_two_turn_e2e"))

        for idx in range(npairs):
            item, qty = self._sample_item_qty(rng)
            avail_low = int(rng.integers(0, qty))
            avail_high = int(rng.integers(qty, qty + 20))
            pid = f"p05_pair_{idx}"
            cases.append(self._build_case(item, qty, avail_low, "slice2_counterfactual_dual", pair_id=pid))
            cases.append(self._build_case(item, qty, avail_high, "slice2_counterfactual_dual", pair_id=pid))

        for _ in range(n3):
            item, qty = self._sample_item_qty(rng)
            avail = int(rng.integers(0, qty + 15))
            prefix = f"[SYS req={int(rng.integers(1000,9999))} tenant=corp-eu mode=live audit=true]\n"
            cases.append(self._build_case(item, qty, avail, "slice3_long_prefix_ood", prefix=prefix))

        return cases

    def sample_train_plain(
        self,
        rng: np.random.Generator,
        batch_size: int,
        forb_sigs: set[str],
    ) -> tuple[list[bytes], list[bytes], list[dict[str, Any]]]:
        prompts, targets, metas = [], [], []
        while len(prompts) < batch_size:
            item, qty = self._sample_item_qty(rng)
            avail = int(rng.integers(0, qty)) if rng.random() < 0.5 else int(rng.integers(qty, qty + 20))
            case = self._build_case(item, qty, avail, "train")
            if case.meta["sig"] in forb_sigs:
                continue
            prompts.append(case.prompt)
            targets.append(case.target)
            metas.append(case.meta)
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
        rng = np.random.default_rng(train_seed)
        forb_sigs = self._forbidden_sigs(test_seed)
        meta_store: dict[int, dict[str, Any]] = {}
        next_handle = [0]

        def sample_fn(batch_size: int, bucket_by_length: bool = True) -> dict[str, Any]:
            p_list, a1_list, o_list, a2_list = [], [], [], []
            handles = np.empty(batch_size, dtype=np.int64)
            i = 0
            while i < batch_size:
                item, qty = self._sample_item_qty(rng)
                avail = int(rng.integers(0, qty)) if rng.random() < 0.5 else int(rng.integers(qty, qty + 20))
                c = self._build_case(item, qty, avail, "train")
                if c.meta["sig"] in forb_sigs:
                    continue
                p1 = f"订单: 订购 {qty} 件 {item}\nACT1: ".encode("utf-8")
                p_list.append(p1)
                a1_list.append(c.turn1_target or b"")
                o_list.append(c.obs or b"")
                a2_list.append(c.turn2_target or b"")
                h = next_handle[0]
                next_handle[0] += 1
                meta_store[h] = c.meta
                handles[i] = h
                i += 1

            if bucket_by_length:
                lengths = np.array(
                    [len(p) + len(a1) + len(o) + len(a2) for p, a1, o, a2 in zip(p_list, a1_list, o_list, a2_list)],
                    dtype=np.int32,
                )
                order = bucket_indices_by_length(lengths)
                p_list = [p_list[int(k)] for k in order]
                a1_list = [a1_list[int(k)] for k in order]
                o_list = [o_list[int(k)] for k in order]
                a2_list = [a2_list[int(k)] for k in order]
                handles = handles[order]

            return {
                "prompts": cipher.encrypt_packed(pack_byte_sequences(p_list)),
                "a1": cipher.encrypt_packed(pack_byte_sequences(a1_list)),
                "obs": cipher.encrypt_packed(pack_byte_sequences(o_list)),
                "a2": cipher.encrypt_packed(pack_byte_sequences(a2_list)),
                "handles": handles,
            }

        def step_turn1_fn(handles: np.ndarray, action1: PackedByteBatch) -> PackedByteBatch:
            dec_a1 = cipher.decrypt_packed(action1).to_list_bytes()
            obs_list: list[bytes] = []
            for h, act in zip(handles, dec_a1):
                meta = meta_store.get(int(h))
                if meta is None:
                    obs_list.append(b'\nOBS: {"ok": false}\nACT2: ')
                    continue
                if act.decode("utf-8", errors="ignore").strip() == meta["expected_a1"]:
                    obs_list.append(f'\nOBS: {{"ok": true, "avail": {meta["avail"]}}}\nACT2: '.encode("utf-8"))
                else:
                    obs_list.append(b'\nOBS: {"ok": false, "err": "bad_query"}\nACT2: ')
            return cipher.encrypt_packed(pack_byte_sequences(obs_list))

        def verify_fn(handles: np.ndarray, actions: Any) -> tuple[np.ndarray, list[dict[str, Any]]]:
            if isinstance(actions, PackedByteBatch):
                act_list = cipher.decrypt_packed(actions).to_list_bytes()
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
            is_two_turn=True,
            time_budget_sec=time_budget_sec,
            max_train_samples=max_train_samples,
            max_verifier_calls=max_verifier_calls,
            sample_fn=sample_fn,
            verify_fn=verify_fn,
            step_turn1_fn=step_turn1_fn,
            max_new_bytes_hint=self.max_new_bytes,
            mode=mode,
        )

    def verify_case(self, meta: dict[str, Any], pred: bytes) -> tuple[float, dict[str, Any]]:
        try:
            text = pred.decode("utf-8").strip()
            obj = json.loads(text)
        except Exception:
            return 0.0, {"ok": False, "reason": "invalid_json"}
        ok = obj == meta["expected_a2_obj"]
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
            paired_slices={"slice2_counterfactual_dual"},
        )
