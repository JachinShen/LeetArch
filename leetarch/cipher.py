"""L1-resident 256-byte lookup table bijection (Full-S_256 pi-cipher) for blind judging."""

from __future__ import annotations

import numpy as np

from .memory_arena import CACHE_LINE_BYTES, alloc_aligned_u8
from .protocol import PackedByteBatch


class ByteCipher:
    """
    Full-S_256 bijective byte permutation over 0..255.
    Both forward and inverse lookup tables occupy exactly 256 bytes (4 x 64B CPU cache lines),
    staying permanently L1d-resident for >10 GB/s single-core vectorized transforms.
    """

    def __init__(self, perm: np.ndarray | None = None, seed: int | None = None) -> None:
        if perm is None:
            if seed is None:
                self._fwd = np.arange(256, dtype=np.uint8)
            else:
                rng = np.random.default_rng(seed)
                self._fwd = rng.permutation(256).astype(np.uint8)
        else:
            arr = np.asarray(perm, dtype=np.uint8)
            if arr.shape != (256,) or np.unique(arr).shape[0] != 256:
                raise ValueError("perm must be a bijection of length 256 over 0..255")
            self._fwd = arr.copy()

        # Store LUTs in 64-byte aligned arrays (exactly 4 cache lines each)
        fwd_aligned = alloc_aligned_u8(256, CACHE_LINE_BYTES)
        fwd_aligned[:] = self._fwd
        self._fwd = fwd_aligned

        inv_aligned = alloc_aligned_u8(256, CACHE_LINE_BYTES)
        inv_aligned[self._fwd] = np.arange(256, dtype=np.uint8)
        self._inv = inv_aligned

    @classmethod
    def identity(cls) -> ByteCipher:
        return cls(perm=None, seed=None)

    @property
    def is_identity(self) -> bool:
        return bool(np.array_equal(self._fwd, np.arange(256, dtype=np.uint8)))

    @property
    def fwd_lut(self) -> np.ndarray:
        return self._fwd

    @property
    def inv_lut(self) -> np.ndarray:
        return self._inv

    def encrypt_array(self, arr: np.ndarray) -> np.ndarray:
        if self.is_identity:
            return arr.copy()
        return self._fwd[arr]

    def decrypt_array(self, arr: np.ndarray) -> np.ndarray:
        if self.is_identity:
            return arr.copy()
        return self._inv[arr]

    def encrypt_bytes(self, data: bytes) -> bytes:
        if self.is_identity or not data:
            return data
        arr = np.frombuffer(data, dtype=np.uint8)
        return self._fwd[arr].tobytes()

    def decrypt_bytes(self, data: bytes) -> bytes:
        if self.is_identity or not data:
            return data
        arr = np.frombuffer(data, dtype=np.uint8)
        return self._inv[arr].tobytes()

    def encrypt_packed(self, batch: PackedByteBatch) -> PackedByteBatch:
        if batch.total_bytes == 0:
            return batch
        out = alloc_aligned_u8(batch.total_bytes, CACHE_LINE_BYTES)
        np.take(self._fwd, batch.data, out=out)
        return PackedByteBatch(data=out, offsets=batch.offsets.copy())

    def decrypt_packed(self, batch: PackedByteBatch) -> PackedByteBatch:
        if batch.total_bytes == 0:
            return batch
        out = alloc_aligned_u8(batch.total_bytes, CACHE_LINE_BYTES)
        np.take(self._inv, batch.data, out=out)
        return PackedByteBatch(data=out, offsets=batch.offsets.copy())
