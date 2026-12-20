"""Core protocol types and contracts for LeetArch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

MAX_PARAMS = 1_000_000
MAX_WEIGHT_BYTES = 4 * 1024 * 1024  # 4 MiB hard cap
V_ALIGN_DEFAULT = 264  # Multiple of 8 for AVX2/NEON SIMD friendliness

ALLOWED_WEIGHT_DTYPES = frozenset(
    {
        np.dtype("float64"),
        np.dtype("float32"),
        np.dtype("float16"),
        np.dtype("int64"),
        np.dtype("int32"),
        np.dtype("int16"),
        np.dtype("int8"),
        np.dtype("uint8"),
        np.dtype("bool"),
    }
)


class JudgeError(Exception):
    """Base class for LeetArch judge errors."""

    status_code: str = "RE"


class ParameterLimitExceeded(JudgeError):
    status_code = "PLE"


class CheatViolation(JudgeError):
    status_code = "CLE"


class TimeLimitExceeded(JudgeError):
    status_code = "TLE"


class MemoryLimitExceeded(JudgeError):
    status_code = "MLE"


class QuotaExceeded(JudgeError):
    status_code = "QE"


@dataclass(frozen=True)
class PackedByteBatch:
    """
    64-byte cache-line aligned, zero-fragmentation CSR byte batch.
    Uses out-of-band framing so all 256 byte values (0..255) are pure payload.

    Sample i (0 <= i < batch_size) is data[offsets[i] : offsets[i + 1]].
    """

    data: np.ndarray  # dtype=np.uint8, 1D C-contiguous, 64-byte aligned start address
    offsets: np.ndarray  # dtype=np.int32, 1D C-contiguous, shape=(batch_size + 1,), offsets[0] == 0

    def __post_init__(self) -> None:
        if self.data.dtype != np.uint8 or self.data.ndim != 1 or not self.data.flags["C_CONTIGUOUS"]:
            raise ValueError("PackedByteBatch.data must be 1D C-contiguous uint8 array")
        if self.offsets.dtype != np.int32 or self.offsets.ndim != 1 or not self.offsets.flags["C_CONTIGUOUS"]:
            raise ValueError("PackedByteBatch.offsets must be 1D C-contiguous int32 array")
        if self.offsets.shape[0] < 1 or int(self.offsets[0]) != 0:
            raise ValueError("PackedByteBatch.offsets must start with 0 and have length >= 1")
        if int(self.offsets[-1]) != int(self.data.shape[0]):
            raise ValueError("PackedByteBatch.offsets[-1] must equal len(data)")

    @property
    def batch_size(self) -> int:
        return int(self.offsets.shape[0] - 1)

    @property
    def lengths(self) -> np.ndarray:
        return self.offsets[1:] - self.offsets[:-1]

    @property
    def total_bytes(self) -> int:
        return int(self.data.shape[0])

    def slice_bytes(self, idx: int) -> bytes:
        start = int(self.offsets[idx])
        end = int(self.offsets[idx + 1])
        return self.data[start:end].tobytes()

    def to_list_bytes(self) -> list[bytes]:
        off = self.offsets
        return [self.data[int(off[i]) : int(off[i + 1])].tobytes() for i in range(self.batch_size)]

    def to_list_arrays(self) -> list[np.ndarray]:
        off = self.offsets
        return [self.data[int(off[i]) : int(off[i + 1])] for i in range(self.batch_size)]

    def subset(self, indices: np.ndarray | list[int]) -> PackedByteBatch:
        from .memory_arena import pack_byte_arrays

        arrs = [self.data[int(self.offsets[i]) : int(self.offsets[i + 1])] for i in indices]
        return pack_byte_arrays(arrs)

    def concat_with(self, *others: PackedByteBatch) -> PackedByteBatch:
        """Element-wise concatenation of same-sized PackedByteBatch instances."""
        from .memory_arena import concat_packed_batches

        return concat_packed_batches([self, *others])


class ProblemEnv:
    """Black-box training & online interaction environment exposed to Solution.fit()."""

    def __init__(
        self,
        problem_id: str,
        is_two_turn: bool,
        time_budget_sec: float,
        max_train_samples: int,
        max_verifier_calls: int,
        sample_fn: Callable[[int, bool], dict[str, Any]],
        verify_fn: Callable[[np.ndarray, Any], tuple[np.ndarray, list[dict[str, Any]]]],
        step_turn1_fn: Callable[[np.ndarray, PackedByteBatch], PackedByteBatch] | None = None,
        distill_task_fn: Callable[[], dict[str, Any] | None] | None = None,
        max_new_bytes_hint: int = 128,
        mode: str = "dev",
    ) -> None:
        self.problem_id = problem_id
        self.is_two_turn = is_two_turn
        self.time_budget_sec = float(time_budget_sec)
        self.max_train_samples = int(max_train_samples)
        self.max_verifier_calls = int(max_verifier_calls)
        self.max_new_bytes_hint = int(max_new_bytes_hint)
        self.mode = mode
        self.train_samples_used = 0
        self.verifier_calls_used = 0
        self._sample_fn = sample_fn
        self._verify_fn = verify_fn
        self._step_turn1_fn = step_turn1_fn
        self._distill_task_fn = distill_task_fn

    def sample_train_packed(self, batch_size: int, bucket_by_length: bool = True) -> dict[str, Any]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.train_samples_used + batch_size > self.max_train_samples:
            raise QuotaExceeded(
                f"Training sample quota exceeded: {self.train_samples_used + batch_size} > {self.max_train_samples}"
            )
        self.train_samples_used += batch_size
        return self._sample_fn(batch_size, bucket_by_length)

    def step_turn1_packed(self, handles: np.ndarray, action1: PackedByteBatch) -> PackedByteBatch:
        if self._step_turn1_fn is None:
            raise RuntimeError("step_turn1_packed is only available for two-turn interactive problems")
        if handles.shape[0] != action1.batch_size:
            raise ValueError("handles and action1 batch sizes must match")
        return self._step_turn1_fn(handles, action1)

    def verify_packed(self, handles: np.ndarray, actions: Any) -> tuple[np.ndarray, list[dict[str, Any]]]:
        n = int(handles.shape[0])
        if self.verifier_calls_used + n > self.max_verifier_calls:
            raise QuotaExceeded(
                f"Verifier quota exceeded: {self.verifier_calls_used + n} > {self.max_verifier_calls}"
            )
        self.verifier_calls_used += n
        return self._verify_fn(handles, actions)

    def get_distill_task(self) -> dict[str, Any] | None:
        if self._distill_task_fn is None:
            return None
        return self._distill_task_fn()


class Solution:
    """Base contract for LeetArch participant architectures."""

    def fit(self, env: ProblemEnv) -> None:
        raise NotImplementedError

    def export_weights(self) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def load_weights(self, weights: dict[str, np.ndarray]) -> None:
        raise NotImplementedError

    def predict_batch(self, prompts: list[bytes], max_new_bytes: int) -> list[bytes]:
        """Optional convenience fallback for users who implement list[bytes] inference."""
        raise NotImplementedError

    def predict_packed(self, prompts: PackedByteBatch, max_new_bytes: int) -> PackedByteBatch:
        from .memory_arena import pack_byte_sequences

        preds = self.predict_batch(prompts.to_list_bytes(), max_new_bytes)
        if len(preds) != prompts.batch_size:
            raise ValueError(f"Expected {prompts.batch_size} predictions, got {len(preds)}")
        return pack_byte_sequences(preds)
