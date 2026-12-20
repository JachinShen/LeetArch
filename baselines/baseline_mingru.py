"""Neutral Baseline 2: Parallel-Scan MinGRU (pure NumPy, V_ALIGN=264, ~250K params)."""

from __future__ import annotations

import time
import numpy as np

from leetarch.protocol import PackedByteBatch, ProblemEnv, Solution

from baselines._common import (
    TOK_EOS,
    V_ALIGN,
    pack_prompt_target_u16,
    pack_prompts_u16,
    rms_norm,
    sgd_step_output_head,
    sigmoid,
    silu,
    trim_generated_to_packed,
)


def _mingru_scan(x: np.ndarray, wz: np.ndarray, wh: np.ndarray) -> np.ndarray:
    """Minimal Gated Recurrent Unit sequence scan: h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde_t."""
    bsz, t, d = x.shape
    z = sigmoid(x @ wz)
    h_tilde = silu(x @ wh)
    h = np.zeros((bsz, d), dtype=np.float32)
    out = np.empty((bsz, t, d), dtype=np.float32)
    one_minus_z = 1.0 - z
    for s in range(t):
        h = one_minus_z[:, s, :] * h + z[:, s, :] * h_tilde[:, s, :]
        out[:, s, :] = h
    return out


class Solution(Solution):
    """
    Compact MinGRU (~248K params, FP32 ~0.99 MB, L2/L3 cache friendly).
    d_model=128, n_layers=3, V_ALIGN=264 (SIMD 8-aligned).
    """

    def __init__(self, d_model: int = 128, n_layers: int = 3) -> None:
        self.d_model = d_model
        self.n_layers = n_layers
        self.weights: dict[str, np.ndarray] = {}

    def _init_weights(self, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        d = self.d_model
        w: dict[str, np.ndarray] = {}
        emb = rng.normal(0.0, 0.02, size=(V_ALIGN, d)).astype(np.float32)
        emb[259:, :] = 0.0
        w["emb"] = emb
        w["norm_f"] = np.ones((d,), dtype=np.float32)
        for i in range(self.n_layers):
            w[f"l{i}_n"] = np.ones((d,), dtype=np.float32)
            w[f"l{i}_wz"] = rng.normal(0.0, 0.02, size=(d, d)).astype(np.float32)
            w[f"l{i}_wh"] = rng.normal(0.0, 0.02, size=(d, d)).astype(np.float32)
            w[f"l{i}_wo"] = rng.normal(0.0, 0.02, size=(d, d)).astype(np.float32)
        self.weights = w

    def _forward_hidden(self, tokens: np.ndarray) -> np.ndarray:
        w = self.weights
        x = w["emb"][tokens]
        for i in range(self.n_layers):
            h = rms_norm(x, w[f"l{i}_n"])
            y = _mingru_scan(h, w[f"l{i}_wz"], w[f"l{i}_wh"])
            x = x + (y @ w[f"l{i}_wo"])
        return rms_norm(x, w["norm_f"])

    def _step_one(self, tok: np.ndarray, states: list[np.ndarray]) -> np.ndarray:
        w = self.weights
        x = w["emb"][tok]  # (B, D)
        for i in range(self.n_layers):
            h = rms_norm(x, w[f"l{i}_n"])
            z = sigmoid(h @ w[f"l{i}_wz"])
            h_tilde = silu(h @ w[f"l{i}_wh"])
            st = (1.0 - z) * states[i] + z * h_tilde
            states[i] = st
            x = x + (st @ w[f"l{i}_wo"])
        return rms_norm(x, w["norm_f"])

    def fit(self, env: ProblemEnv) -> None:
        self._init_weights(seed=7)
        t0 = time.process_time()
        budget = max(0.5, env.time_budget_sec * 0.7)
        steps = min(6, max(1, int(env.max_train_samples // 16)))
        for _ in range(steps):
            if time.process_time() - t0 >= budget:
                break
            batch = env.sample_train_packed(16, bucket_by_length=True)
            prompts = batch["prompts"].concat_with(batch["a1"], batch["obs"]) if env.is_two_turn else batch["prompts"]
            targets = batch["a2"] if env.is_two_turn else batch["targets"]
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
        states = [np.zeros((bsz, self.d_model), dtype=np.float32) for _ in range(self.n_layers)]
        h_last = np.zeros((bsz, self.d_model), dtype=np.float32)

        # Prefill prompts step-by-step preserving exact per-sequence length
        max_l = int(np.max(lens))
        for s in range(max_l):
            h_cur = self._step_one(ctx_tokens[:, s], states)
            active = s == (lens - 1)
            if np.any(active):
                h_last[active] = h_cur[active]

        out_seqs: list[list[int]] = [[] for _ in range(bsz)]
        finished = np.zeros(bsz, dtype=np.bool_)
        for _ in range(max_steps):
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
            h_last = self._step_one(next_tok, states)

        return trim_generated_to_packed([np.array(s, dtype=np.uint16) for s in out_seqs])
