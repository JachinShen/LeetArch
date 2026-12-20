"""64-byte cache-line aligned byte buffers, length bucketing, and shared_memory zero-copy helpers."""

from __future__ import annotations

from multiprocessing import shared_memory
from typing import Sequence

import numpy as np

from .protocol import PackedByteBatch

CACHE_LINE_BYTES = 64


def alloc_aligned_u8(nbytes: int, alignment: int = CACHE_LINE_BYTES) -> np.ndarray:
    """Allocate a 1D C-contiguous uint8 array whose starting pointer is aligned to `alignment` bytes."""
    if nbytes < 0:
        raise ValueError("nbytes must be non-negative")
    size = max(1, int(nbytes))
    raw = np.empty(size + alignment, dtype=np.uint8)
    addr = raw.ctypes.data
    offset = (-addr) % alignment
    view = raw[offset : offset + nbytes]
    assert nbytes == 0 or (view.ctypes.data % alignment == 0)
    return view


def pack_byte_sequences(sequences: Sequence[bytes | bytearray | memoryview]) -> PackedByteBatch:
    """Pack Python byte sequences into a 64B-aligned CSR PackedByteBatch."""
    n = len(sequences)
    offsets = np.empty(n + 1, dtype=np.int32)
    offsets[0] = 0
    total = 0
    for i, seq in enumerate(sequences):
        total += len(seq)
        offsets[i + 1] = total
    data = alloc_aligned_u8(total, CACHE_LINE_BYTES)
    pos = 0
    for seq in sequences:
        m = len(seq)
        if m:
            data[pos : pos + m] = np.frombuffer(seq, dtype=np.uint8)
            pos += m
    return PackedByteBatch(data=data, offsets=offsets)


def pack_byte_arrays(arrays: Sequence[np.ndarray]) -> PackedByteBatch:
    """Pack 1D uint8 NumPy arrays into a 64B-aligned CSR PackedByteBatch."""
    n = len(arrays)
    offsets = np.empty(n + 1, dtype=np.int32)
    offsets[0] = 0
    total = 0
    for i, arr in enumerate(arrays):
        total += int(arr.shape[0])
        offsets[i + 1] = total
    data = alloc_aligned_u8(total, CACHE_LINE_BYTES)
    pos = 0
    for arr in arrays:
        m = int(arr.shape[0])
        if m:
            data[pos : pos + m] = arr if arr.dtype == np.uint8 else arr.astype(np.uint8, copy=False)
            pos += m
    return PackedByteBatch(data=data, offsets=offsets)


def concat_packed_batches(batches: Sequence[PackedByteBatch]) -> PackedByteBatch:
    """Element-wise concatenate multiple PackedByteBatch objects with identical batch_size."""
    if not batches:
        raise ValueError("batches must not be empty")
    bsz = batches[0].batch_size
    for b in batches[1:]:
        if b.batch_size != bsz:
            raise ValueError("All batches must have identical batch_size")
    total_len = sum(b.total_bytes for b in batches)
    out_data = alloc_aligned_u8(total_len, CACHE_LINE_BYTES)
    out_offsets = np.empty(bsz + 1, dtype=np.int32)
    out_offsets[0] = 0
    pos = 0
    for i in range(bsz):
        for b in batches:
            s = int(b.offsets[i])
            e = int(b.offsets[i + 1])
            m = e - s
            if m:
                out_data[pos : pos + m] = b.data[s:e]
                pos += m
        out_offsets[i + 1] = pos
    return PackedByteBatch(data=out_data, offsets=out_offsets)


def bucket_indices_by_length(lengths: np.ndarray, micro_batch_size: int | None = None) -> np.ndarray:
    """Return permutation indices sorting sequences by length (stable) to minimize padding waste."""
    order = np.argsort(lengths, kind="stable").astype(np.int32)
    if micro_batch_size is None or micro_batch_size <= 0:
        return order
    return order


def padding_waste_ratio(lengths: np.ndarray, micro_batch_size: int = 32) -> float:
    """Compute average padding waste ratio across contiguous length-bucketed micro-batches."""
    n = int(lengths.shape[0])
    if n == 0:
        return 0.0
    total_padded = 0
    total_real = int(np.sum(lengths))
    for i in range(0, n, micro_batch_size):
        chunk = lengths[i : i + micro_batch_size]
        max_len = int(np.max(chunk))
        total_padded += max_len * int(chunk.shape[0])
    if total_padded == 0:
        return 0.0
    return (total_padded - total_real) / float(total_padded)


def pack_weights_to_shm(weights: dict[str, np.ndarray]) -> tuple[list[dict], list[shared_memory.SharedMemory]]:
    """
    Copy a weight dict into page-aligned POSIX shared memory segments for zero-copy IPC.
    Returns (metadata_list, shm_handles). Caller must unlink shm_handles when done.
    """
    meta: list[dict] = []
    handles: list[shared_memory.SharedMemory] = []
    for name, arr in weights.items():
        c_arr = np.ascontiguousarray(arr)
        nbytes = max(1, int(c_arr.nbytes))
        shm = shared_memory.SharedMemory(create=True, size=nbytes)
        if c_arr.nbytes > 0:
            buf = np.ndarray(c_arr.shape, dtype=c_arr.dtype, buffer=shm.buf[: c_arr.nbytes])
            buf[:] = c_arr
        meta.append(
            {
                "name": name,
                "shm_name": shm.name,
                "shape": list(c_arr.shape),
                "dtype": str(c_arr.dtype),
                "nbytes": int(c_arr.nbytes),
            }
        )
        handles.append(shm)
    return meta, handles


def load_weights_from_shm(meta: list[dict], copy: bool = True) -> dict[str, np.ndarray]:
    """Attach to shared memory segments described by `meta` and reconstruct the weight dict."""
    out: dict[str, np.ndarray] = {}
    for entry in meta:
        shm = shared_memory.SharedMemory(name=entry["shm_name"])
        try:
            dtype = np.dtype(entry["dtype"])
            shape = tuple(entry["shape"])
            nbytes = int(entry["nbytes"])
            if nbytes == 0:
                arr = np.empty(shape, dtype=dtype)
            else:
                view = np.ndarray(shape, dtype=dtype, buffer=shm.buf[:nbytes])
                arr = view.copy() if copy else view
            out[entry["name"]] = arr
        finally:
            shm.close()
    return out


def pack_batch_to_shm(batch: PackedByteBatch) -> tuple[dict, list[shared_memory.SharedMemory]]:
    """Place a PackedByteBatch in POSIX shared memory for zero-copy IPC."""
    data_nbytes = max(1, int(batch.data.nbytes))
    off_nbytes = max(1, int(batch.offsets.nbytes))
    shm_data = shared_memory.SharedMemory(create=True, size=data_nbytes)
    shm_off = shared_memory.SharedMemory(create=True, size=off_nbytes)
    if batch.data.nbytes > 0:
        np.ndarray(batch.data.shape, dtype=np.uint8, buffer=shm_data.buf[: batch.data.nbytes])[:] = batch.data
    np.ndarray(batch.offsets.shape, dtype=np.int32, buffer=shm_off.buf[: batch.offsets.nbytes])[:] = batch.offsets
    meta = {
        "data_shm": shm_data.name,
        "data_len": int(batch.data.shape[0]),
        "off_shm": shm_off.name,
        "off_len": int(batch.offsets.shape[0]),
    }
    return meta, [shm_data, shm_off]


def load_batch_from_shm(meta: dict, copy: bool = True) -> PackedByteBatch:
    """Reconstruct a 64B-aligned PackedByteBatch from shared memory."""
    shm_data = shared_memory.SharedMemory(name=meta["data_shm"])
    shm_off = shared_memory.SharedMemory(name=meta["off_shm"])
    try:
        data_len = int(meta["data_len"])
        off_len = int(meta["off_len"])
        if copy:
            data = alloc_aligned_u8(data_len, CACHE_LINE_BYTES)
            if data_len > 0:
                data[:] = np.frombuffer(shm_data.buf[:data_len], dtype=np.uint8)
            offsets = np.frombuffer(shm_off.buf[: off_len * 4], dtype=np.int32).copy()
        else:
            data = np.frombuffer(shm_data.buf[:data_len], dtype=np.uint8) if data_len > 0 else alloc_aligned_u8(0)
            offsets = np.frombuffer(shm_off.buf[: off_len * 4], dtype=np.int32)
        return PackedByteBatch(data=data, offsets=offsets)
    finally:
        shm_data.close()
        shm_off.close()


def cleanup_shm(handles: Sequence[shared_memory.SharedMemory]) -> None:
    """Safely close and unlink shared memory handles."""
    for shm in handles:
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            pass
