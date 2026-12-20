"""Problem registry for LeetArch v1.0 (P01 - P06)."""

from __future__ import annotations

from .base import BaseProblem, EvalCase
from .p01_carry_addition import CarryAdditionProblem
from .p02_precedence_math import PrecedenceMathProblem
from .p03_kv_ledger import KVLedgerProblem
from .p04_schema_json import SchemaJSONProblem
from .p05_closed_loop_tool import ClosedLoopToolProblem
from .p06_fast_rule_distill import FastRuleDistillProblem

PROBLEM_REGISTRY: dict[str, type[BaseProblem]] = {
    "P01": CarryAdditionProblem,
    "P02": PrecedenceMathProblem,
    "P03": KVLedgerProblem,
    "P04": SchemaJSONProblem,
    "P05": ClosedLoopToolProblem,
    "P06": FastRuleDistillProblem,
}


def get_problem(problem_id: str, seed: int = 2026) -> BaseProblem:
    if problem_id not in PROBLEM_REGISTRY:
        raise KeyError(f"Unknown problem_id '{problem_id}'. Available: {list(PROBLEM_REGISTRY.keys())}")
    return PROBLEM_REGISTRY[problem_id](seed=seed)


__all__ = [
    "BaseProblem",
    "EvalCase",
    "PROBLEM_REGISTRY",
    "get_problem",
    "CarryAdditionProblem",
    "PrecedenceMathProblem",
    "KVLedgerProblem",
    "SchemaJSONProblem",
    "ClosedLoopToolProblem",
    "FastRuleDistillProblem",
]
