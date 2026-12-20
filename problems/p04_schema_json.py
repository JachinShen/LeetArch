"""P04: Schema-JSON (bilingual instructions to strict multi-line 2-space indented JSON + online RLVR)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from .base import BaseProblem, EvalCase, score_simple_and_paired

SLICE_WEIGHTS = {
    "slice1_bilingual_multiline": 40.0,
    "slice2_canary_flip_dual": 35.0,
    "slice3_long_prefix_ood": 25.0,
}

ENV_SYNONYMS = {
    "gray": ["灰度", "canary", "gray"],
    "prod": ["生产", "线上", "prod", "production"],
    "staging": ["预发", "staging"],
}


def _format_deploy_json(h1: str, p1: int, h2: str, p2: int, env: str, canary: bool, ratio: int) -> str:
    args: dict[str, Any] = {
        "nodes": [{"h": h1, "p": p1}, {"h": h2, "p": p2}],
        "env": env,
        "canary": canary,
    }
    if canary:
        args["ratio"] = ratio
    obj = {"tool": "deploy", "args": args}
    return json.dumps(obj, indent=2, ensure_ascii=False)


def _format_prompt(
    h1: str, p1: int, h2: str, p2: int, env_word: str, canary: bool, ratio: int, lang: str, prefix: str = ""
) -> str:
    if lang == "zh":
        c_part = f"开启灰度（比例 {ratio}）" if canary else "关闭灰度"
        body = f"部署服务：节点 {h1} 开 {p1} 端口，节点 {h2} 开 {p2} 端口，走{env_word}环境，{c_part}\nJSON:\n"
    else:
        c_part = f"canary on (ratio {ratio})" if canary else "canary off"
        body = f"Deploy service: node {h1} port {p1}, node {h2} port {p2}, env {env_word}, {c_part}\nJSON:\n"
    return f"{prefix}{body}"


def _sample_spec(rng: np.random.Generator, force_canary: bool | None = None) -> dict[str, Any]:
    nums = rng.choice(np.arange(1, 10), size=2, replace=False)
    h1, h2 = f"s{int(nums[0])}", f"s{int(nums[1])}"
    ports = [80, 443, 3000, 5000, 8000, 8080, 8443, 9090]
    p1, p2 = int(rng.choice(ports)), int(rng.choice(ports))
    env = str(rng.choice(list(ENV_SYNONYMS.keys())))
    lang = "zh" if rng.random() < 0.5 else "en"
    env_word = str(rng.choice(ENV_SYNONYMS[env]))
    canary = bool(rng.random() < 0.5) if force_canary is None else force_canary
    ratio = int(rng.choice([5, 10, 20, 25, 50]))
    return {
        "h1": h1,
        "p1": p1,
        "h2": h2,
        "p2": p2,
        "env": env,
        "env_word": env_word,
        "canary": canary,
        "ratio": ratio,
        "lang": lang,
    }


def _make_gateway_prefix(rng: np.random.Generator) -> str:
    rid = int(rng.integers(10000, 99999))
    zone = str(rng.choice(["cn-sh", "eu-zh", "us-west", "ap-sg"]))
    ts = int(rng.integers(1700000000, 1799999999))
    return f"[GW ts={ts} rid={rid} zone={zone} proto=http2 hop=3 status=ok trace=a{rid}b{rid % 97}]\n"


class SchemaJSONProblem(BaseProblem):
    problem_id = "P04"
    title = "Schema-JSON"
    is_two_turn = False
    max_new_bytes = 220

    def _build_case(self, spec: dict[str, Any], slice_name: str, pair_id: str | None = None, prefix: str = "") -> EvalCase:
        prompt = _format_prompt(
            spec["h1"],
            spec["p1"],
            spec["h2"],
            spec["p2"],
            spec["env_word"],
            spec["canary"],
            spec["ratio"],
            spec["lang"],
            prefix=prefix,
        )
        target = _format_deploy_json(
            spec["h1"], spec["p1"], spec["h2"], spec["p2"], spec["env"], spec["canary"], spec["ratio"]
        )
        expected_obj = json.loads(target)
        meta = {
            "expected_obj": expected_obj,
            "expected": target,
            "canary": spec["canary"],
            "sig": f"p04:{spec['h1']}:{spec['p1']}:{spec['h2']}:{spec['p2']}:{spec['env']}:{spec['canary']}:{spec['ratio']}:{spec['lang']}",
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
        n1 = 45 if fast else 180
        npairs = 10 if fast else 30
        n3 = 30 if fast else 120
        cases: list[EvalCase] = []

        for _ in range(n1):
            cases.append(self._build_case(_sample_spec(rng), "slice1_bilingual_multiline"))

        for idx in range(npairs):
            base = _sample_spec(rng, force_canary=True)
            neg = dict(base)
            neg["canary"] = False
            pid = f"p04_pair_{idx}"
            cases.append(self._build_case(base, "slice2_canary_flip_dual", pair_id=pid))
            cases.append(self._build_case(neg, "slice2_canary_flip_dual", pair_id=pid))

        for _ in range(n3):
            prefix = _make_gateway_prefix(rng)
            cases.append(self._build_case(_sample_spec(rng), "slice3_long_prefix_ood", prefix=prefix))

        return cases

    def sample_train_plain(
        self,
        rng: np.random.Generator,
        batch_size: int,
        forb_sigs: set[str],
    ) -> tuple[list[bytes], list[bytes], list[dict[str, Any]]]:
        """
        Noisy training stream per whitepaper section 5 P04:
        25% strictly compliant multi-line JSON, 75% noisy format habits so RLVR/self-bootstrap shines.
        """
        prompts: list[bytes] = []
        targets: list[bytes] = []
        metas: list[dict[str, Any]] = []
        while len(prompts) < batch_size:
            spec = _sample_spec(rng)
            case = self._build_case(spec, "train")
            if case.meta["sig"] in forb_sigs:
                continue
            habit = int(rng.integers(0, 4))
            target_str = case.meta["expected"]
            if habit == 1:
                # Unnormalized synonym enum
                obj = json.loads(target_str)
                obj["args"]["env"] = spec["env_word"]
                target_str = json.dumps(obj, indent=2, ensure_ascii=False)
            elif habit == 2:
                # Forbidden ratio field included as null when canary=False, or wrong compact style
                obj = json.loads(target_str)
                if not spec["canary"]:
                    obj["args"]["ratio"] = None
                target_str = json.dumps(obj, ensure_ascii=False)
            elif habit == 3:
                # Single-quoted pseudo JSON
                target_str = target_str.replace('"', "'")
            prompts.append(case.prompt)
            targets.append(target_str.encode("utf-8"))
            metas.append(case.meta)
        return prompts, targets, metas

    def verify_case(self, meta: dict[str, Any], pred: bytes) -> tuple[float, dict[str, Any]]:
        try:
            text = pred.decode("utf-8").strip()
        except UnicodeDecodeError:
            return 0.0, {"ok": False, "reason": "utf8_error"}
        try:
            obj = json.loads(text)
        except Exception:
            return 0.0, {"ok": False, "reason": "invalid_json"}

        # Strict schema & type checks (bool must not impersonate int)
        if not isinstance(obj, dict) or set(obj.keys()) != {"tool", "args"}:
            return 0.2, {"ok": False, "reason": "bad_top_keys"}
        args = obj.get("args")
        if not isinstance(args, dict):
            return 0.2, {"ok": False, "reason": "bad_args"}
        canary = args.get("canary")
        if not isinstance(canary, bool):
            return 0.3, {"ok": False, "reason": "canary_not_bool"}
        if canary and "ratio" not in args:
            return 0.4, {"ok": False, "reason": "missing_ratio"}
        if not canary and "ratio" in args:
            return 0.4, {"ok": False, "reason": "forbidden_ratio_present"}
        if "ratio" in args and (isinstance(args["ratio"], bool) or not isinstance(args["ratio"], int)):
            return 0.4, {"ok": False, "reason": "ratio_not_int"}

        # Exact value equality
        if obj != meta["expected_obj"]:
            return 0.5, {"ok": False, "reason": "value_mismatch"}

        # Multi-line 2-space pretty-print check
        expected_multiline = meta["expected"].strip()
        if "\n" not in text or text != expected_multiline:
            return 0.7, {"ok": False, "reason": "formatting_not_2space_multiline"}

        return 1.0, {"ok": True}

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
            paired_slices={"slice2_canary_flip_dual"},
        )
