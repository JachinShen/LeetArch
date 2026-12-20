"""Neutral Baseline 3: Multi-scale Causal Dilated Gated ConvNet (pure NumPy, V_ALIGN=264, ~250K params)."""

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


def _causal_dilated_conv1d(x: np.ndarray, k_weight: np.ndarray, dilation: int) -> np.ndarray:
    """
    Causal 1D depthwise/channel-mixing conv with kernel size K=3.
    x: (B, T, D), k_weight: (3, D, D)
    """
    bsz, t, d = x.shape
    out = x @ k_weight[2]  # offset 0
    if t > dilation:
        out[:, dilation:, :] += x[:, :-dilation, :] @ k_weight[1]
    if t > 2 * dilation:
        out[:, 2 * dilation :, :] += x[:, : -2 * dilation, :] @ k_weight[0]
    return out


class Solution(Solution):
    """
    Compact Multi-scale Causal Dilated Gated ConvNet (~251K params, FP32 ~1.0 MB).
    d_model=128, dilations=(1, 2, 4, 8) using depthwise-style factorized convs + gating, V_ALIGN=264.
    """

    def __init__(self, d_model: int = 128, dilations: tuple[int, ...] = (1, 2, 4)) -> None:
        self.d_model = d_model
        self.dilations = dilations
        self.weights: dict[str, np.ndarray] = {}

    def _init_weights(self, seed: int = 19) -> None:
        rng = np.random.default_rng(seed)
        d = self.d_model
        w: dict[str, np.ndarray] = {}
        emb = rng.normal(0.0, 0.02, size=(V_ALIGN, d)).astype(np.float32)
        emb[259:, :] = 0.0
        w["emb"] = emb
        w["norm_f"] = np.ones((d,), dtype=np.float32)
        for i in range(len(self.dilations)):
            w[f"l{i}_n"] = np.ones((d,), dtype=np.float32)
            # Factorized 3-tap causal conv: (3, D, D) would be 49K/layer -> 147K total + gating
            w[f"l{i}_k"] = rng.normal(0.0, 0.02, size=(3, d, d)).astype(np.float32)
            w[f"l{i}_wg"] = rng.normal(0.0, 0.02, size=(d, d)).astype(np.float32)
        self.weights = w

    def _forward_hidden(self, tokens: np.ndarray) -> np.ndarray:
        w = self.weights
        x = w["emb"][tokens]
        for i, dil in enumerate(self.dilations):
            h = rms_norm(x, w[f"l{i}_n"])
            c = _causal_dilated_conv1d(h, w[f"l{i}_k"], dilation=dil)
            g = sigmoid(h @ w[f"l{i}_wg"])
            x = x + silu(c) * g
        return rms_norm(x, w["norm_f"])

    def fit(self, env: ProblemEnv) -> None:
        self._init_weights(seed=19)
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
            if np.any(cur_lens >= cur.shape[1]):
                cur = np.concatenate([cur, next_col], axis=1)
                cur_lens = np.minimum(cur_lens + 1, cur.shape[1])

        return trim_generated_to_packed([np.array(s, dtype=np.uint16) for s in out_seqs])
