"""Neutral Baseline 1: Pre-LN RoPE Transformer (pure NumPy, V_ALIGN=264, ~250K params)."""

from __future__ import annotations

import time
import numpy as np

from leetarch.protocol import PackedByteBatch, ProblemEnv, Solution

from baselines._common import (
    TOK_EOS,
    V_ALIGN,
    apply_rope,
    build_rope_cache,
    pack_prompt_target_u16,
    pack_prompts_u16,
    rms_norm,
    sgd_step_output_head,
    silu,
    softmax,
    trim_generated_to_packed,
)


class Solution(Solution):
    """
    Compact Pre-LN RoPE Transformer (~251K params, FP32 ~1.0 MB, fits comfortably in L2/L3 cache).
    d_model=96, n_heads=4, n_layers=2, d_ff=256, V_ALIGN=264 (SIMD 8-aligned).
    """

    def __init__(self, d_model: int = 96, n_heads: int = 4, n_layers: int = 2, d_ff: int = 256, max_len: int = 512) -> None:
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.max_len = max_len
        self.weights: dict[str, np.ndarray] = {}
        self._cos, self._sin = build_rope_cache(max_len, self.head_dim)

    def _init_weights(self, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        d = self.d_model
        w: dict[str, np.ndarray] = {}
        emb = rng.normal(0.0, 0.02, size=(V_ALIGN, d)).astype(np.float32)
        emb[259:, :] = 0.0  # Keep SIMD alignment padding slots at zero
        w["emb"] = emb
        w["norm_f"] = np.ones((d,), dtype=np.float32)
        for i in range(self.n_layers):
            w[f"l{i}_n1"] = np.ones((d,), dtype=np.float32)
            w[f"l{i}_wqkv"] = rng.normal(0.0, 0.02, size=(d, 3 * d)).astype(np.float32)
            w[f"l{i}_wo"] = rng.normal(0.0, 0.02, size=(d, d)).astype(np.float32)
            w[f"l{i}_n2"] = np.ones((d,), dtype=np.float32)
            w[f"l{i}_w1"] = rng.normal(0.0, 0.02, size=(d, self.d_ff)).astype(np.float32)
            w[f"l{i}_w2"] = rng.normal(0.0, 0.02, size=(self.d_ff, d)).astype(np.float32)
        self.weights = w

    def _forward_hidden(self, tokens: np.ndarray) -> np.ndarray:
        """tokens: (B, T) uint16 -> hidden states (B, T, D) float32."""
        w = self.weights
        bsz, t = tokens.shape
        x = w["emb"][tokens]  # (B, T, D)
        causal_mask = np.triu(np.full((t, t), -1e9, dtype=np.float32), k=1)[None, None, :, :]
        scale = np.float32(1.0 / np.sqrt(float(self.head_dim)))

        for i in range(self.n_layers):
            h = rms_norm(x, w[f"l{i}_n1"])
            qkv = h @ w[f"l{i}_wqkv"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(bsz, t, self.n_heads, self.head_dim)
            k = k.reshape(bsz, t, self.n_heads, self.head_dim)
            v = v.reshape(bsz, t, self.n_heads, self.head_dim)
            q = apply_rope(q, self._cos, self._sin).transpose(0, 2, 1, 3)
            k = apply_rope(k, self._cos, self._sin).transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)

            scores = (q @ k.transpose(0, 1, 3, 2)) * scale + causal_mask
            attn = softmax(scores, axis=-1)
            out = (attn @ v).transpose(0, 2, 1, 3).reshape(bsz, t, self.d_model)
            x = x + (out @ w[f"l{i}_wo"])

            h2 = rms_norm(x, w[f"l{i}_n2"])
            x = x + (silu(h2 @ w[f"l{i}_w1"]) @ w[f"l{i}_w2"])

        return rms_norm(x, w["norm_f"])

    def fit(self, env: ProblemEnv) -> None:
        self._init_weights(seed=42)
        t0 = time.process_time()
        budget = max(0.5, env.time_budget_sec * 0.7)
        steps = min(6, max(1, int(env.max_train_samples // 16)))
        for _ in range(steps):
            if time.process_time() - t0 >= budget:
                break
            batch = env.sample_train_packed(16, bucket_by_length=True)
            prompts = batch["prompts"]
            if env.is_two_turn:
                prompts = batch["prompts"].concat_with(batch["a1"], batch["obs"])
                targets = batch["a2"]
            else:
                targets = batch["targets"]
            tokens, loss_mask = pack_prompt_target_u16(prompts, targets, max_seq_len=96)
            if tokens.shape[1] < 2:
                continue
            h = self._forward_hidden(tokens[:, :-1])
            mask = loss_mask[:, 1:]
            if np.any(mask):
                sgd_step_output_head(self.weights["emb"], h[mask], tokens[:, 1:][mask].astype(np.int64), lr=0.08)

    def export_weights(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.weights.items()}

    def load_weights(self, weights: dict[str, np.ndarray]) -> None:
        self.weights = {k: np.ascontiguousarray(v) for k, v in weights.items()}

    def predict_packed(self, prompts: PackedByteBatch, max_new_bytes: int) -> PackedByteBatch:
        bsz = prompts.batch_size
        if bsz == 0:
            return trim_generated_to_packed([])
        max_steps = min(max_new_bytes, 16)
        ctx_tokens, lens = pack_prompts_u16(prompts, max_prompt_len=256)
        out_seqs: list[list[int]] = [[] for _ in range(bsz)]
        finished = np.zeros(bsz, dtype=np.bool_)

        cur = ctx_tokens
        cur_lens = lens.copy()
        for _ in range(max_steps):
            h = self._forward_hidden(cur)
            last_idx = np.clip(cur_lens - 1, 0, h.shape[1] - 1)
            h_last = h[np.arange(bsz), last_idx]
            logits = h_last @ self.weights["emb"].T
            next_tok = np.argmax(logits, axis=-1).astype(np.uint16)

            for i in range(bsz):
                if finished[i]:
                    continue
                tok = int(next_tok[i])
                if tok == TOK_EOS or tok >= 256:
                    finished[i] = True
                else:
                    out_seqs[i].append(tok)
            if np.all(finished):
                break
            next_col = np.full((bsz, 1), TOK_EOS, dtype=np.uint16)
            for i in range(bsz):
                pos = int(cur_lens[i])
                if pos < cur.shape[1]:
                    cur[i, pos] = next_tok[i]
                    cur_lens[i] = pos + 1
                else:
                    next_col[i, 0] = next_tok[i]
            if np.any(cur_lens >= cur.shape[1]) and cur.shape[1] < self.max_len:
                cur = np.concatenate([cur, next_col], axis=1)
                cur_lens = np.minimum(cur_lens + 1, cur.shape[1])

        return trim_generated_to_packed([np.array(s, dtype=np.uint16) for s in out_seqs])
