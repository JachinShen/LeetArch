"""Shared SIMD-aligned NumPy utilities for LeetArch neutral baselines."""

from __future__ import annotations

import numpy as np

from leetarch.memory_arena import pack_byte_arrays
from leetarch.protocol import PackedByteBatch, V_ALIGN_DEFAULT

V_ALIGN = V_ALIGN_DEFAULT  # 264 (multiple of 8 for AVX2/NEON)
TOK_EOS = 256
TOK_PAD = 257
TOK_BOS = 258


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def rms_norm(x: np.ndarray, g: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * g


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def build_rope_cache(max_len: int, head_dim: int, base: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float32) / float(half)))
    pos = np.arange(max_len, dtype=np.float32)[:, None]
    freqs = pos * inv_freq[None, :]
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply rotary position embedding to x of shape (B, T, H, Dh)."""
    t = x.shape[1]
    c = cos[:t][None, :, None, :]
    s = sin[:t][None, :, None, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


def pack_prompt_target_u16(
    prompts: PackedByteBatch,
    targets: PackedByteBatch,
    max_seq_len: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build compact uint16 input tokens (B, T) and target loss mask (B, T) from packed CSR batches.
    Unused padding uses TOK_PAD=257.
    """
    bsz = prompts.batch_size
    p_lens = prompts.lengths
    t_lens = targets.lengths
    max_t = int(min(max_seq_len, int(np.max(p_lens + t_lens)) + 1))
    tokens = np.full((bsz, max_t), TOK_PAD, dtype=np.uint16)
    loss_mask = np.zeros((bsz, max_t), dtype=np.bool_)

    for i in range(bsz):
        ps, pe = int(prompts.offsets[i]), int(prompts.offsets[i + 1])
        ts, te = int(targets.offsets[i]), int(targets.offsets[i + 1])
        p_arr = prompts.data[ps:pe].astype(np.uint16)
        t_arr = targets.data[ts:te].astype(np.uint16)
        seq = np.concatenate([p_arr, t_arr, np.array([TOK_EOS], dtype=np.uint16)])
        if seq.shape[0] > max_t:
            seq = seq[-max_t:]
            p_start = max(0, max_t - t_arr.shape[0] - 1)
        else:
            p_start = p_arr.shape[0]
        tokens[i, : seq.shape[0]] = seq
        if p_start < seq.shape[0]:
            loss_mask[i, p_start : seq.shape[0]] = True
    return tokens, loss_mask


def pack_prompts_u16(prompts: PackedByteBatch, max_prompt_len: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Build compact uint16 prompt matrix (B, T_max) and actual lengths."""
    bsz = prompts.batch_size
    lens = np.minimum(prompts.lengths, max_prompt_len).astype(np.int32)
    max_t = max(1, int(np.max(lens))) if bsz > 0 else 1
    out = np.full((bsz, max_t), TOK_PAD, dtype=np.uint16)
    for i in range(bsz):
        s, e = int(prompts.offsets[i]), int(prompts.offsets[i + 1])
        arr = prompts.data[s:e]
        if arr.shape[0] > max_prompt_len:
            arr = arr[-max_prompt_len:]
        out[i, : arr.shape[0]] = arr.astype(np.uint16)
    return out, lens


def trim_generated_to_packed(gen_tokens: list[np.ndarray]) -> PackedByteBatch:
    """Convert generated token IDs (stripping >=256 control tokens) back to a 64B-aligned PackedByteBatch."""
    cleaned: list[np.ndarray] = []
    for seq in gen_tokens:
        # Stop at first control token (>= 256)
        stop = np.nonzero(seq >= 256)[0]
        if stop.size > 0:
            seq = seq[: int(stop[0])]
        cleaned.append(seq.astype(np.uint8))
    return pack_byte_arrays(cleaned)


def sgd_step_output_head(
    w_emb: np.ndarray,
    h_last: np.ndarray,
    targets: np.ndarray,
    lr: float = 0.05,
) -> float:
    """Fast vectorized Adam/SGD update on the tied LM head (output projection) for quick baseline convergence."""
    n = h_last.shape[0]
    if n == 0:
        return 0.0
    logits = h_last @ w_emb.T  # (N, V_ALIGN)
    probs = softmax(logits, axis=-1)
    loss = -float(np.mean(np.log(np.clip(probs[np.arange(n), targets], 1e-8, 1.0))))
    probs[np.arange(n), targets] -= 1.0
    probs /= float(n)
    grad_w = probs.T @ h_last
    w_emb -= lr * grad_w
    return loss
