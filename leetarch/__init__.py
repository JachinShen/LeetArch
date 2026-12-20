"""LeetArch: <= 1M parameter CPU-cache-friendly neural architecture online judge."""

from .cipher import ByteCipher
from .memory_arena import alloc_aligned_u8, bucket_indices_by_length, pack_byte_sequences
from .protocol import (
    ALLOWED_WEIGHT_DTYPES,
    MAX_PARAMS,
    MAX_WEIGHT_BYTES,
    V_ALIGN_DEFAULT,
    CheatViolation,
    MemoryLimitExceeded,
    PackedByteBatch,
    ParameterLimitExceeded,
    ProblemEnv,
    QuotaExceeded,
    Solution,
    TimeLimitExceeded,
)
from .scorer import compute_weighted_total, load_judge_config, sign_scorecard

__version__ = "1.0.0"

__all__ = [
    "ALLOWED_WEIGHT_DTYPES",
    "ByteCipher",
    "CheatViolation",
    "MAX_PARAMS",
    "MAX_WEIGHT_BYTES",
    "MemoryLimitExceeded",
    "PackedByteBatch",
    "ParameterLimitExceeded",
    "ProblemEnv",
    "QuotaExceeded",
    "Solution",
    "TimeLimitExceeded",
    "V_ALIGN_DEFAULT",
    "alloc_aligned_u8",
    "bucket_indices_by_length",
    "compute_weighted_total",
    "load_judge_config",
    "pack_byte_sequences",
    "sign_scorecard",
]
