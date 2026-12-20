"""Shared PyTorch (CPU) training, KV-cached inference, and weight-export engine for LeetArch baselines."""

from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from leetarch.memory_arena import pack_byte_arrays
from leetarch.protocol import PackedByteBatch, ProblemEnv, QuotaExceeded, Solution, V_ALIGN_DEFAULT

V_ALIGN = V_ALIGN_DEFAULT  # 264 (SIMD 8-aligned)
TOK_EOS = 256
TOK_PAD = 257
TOK_BOS = 258


def configure_cpu_threads() -> None:
    threads = max(1, int(os.environ.get("OMP_NUM_THREADS", "2")))
    try:
        torch.set_num_threads(threads)
    except Exception:
        pass


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def precompute_rope(max_len: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
    pos = torch.arange(max_len, dtype=torch.float32)
    angles = torch.outer(pos, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
    """Apply rotary position embedding to x: (B, H, T, Dh)."""
    t = x.shape[2]
    c = cos[pos_offset : pos_offset + t].unsqueeze(0).unsqueeze(0)
    s = sin[pos_offset : pos_offset + t].unsqueeze(0).unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


def pack_sft_tensors(
    prompts: PackedByteBatch,
    targets: PackedByteBatch,
    max_seq_len: int = 256,
    keep_mask: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Pack CSR prompts + targets into (input_ids, label_ids) with -100 on prompt/pad positions."""
    bsz = prompts.batch_size
    idxs = [i for i in range(bsz) if keep_mask is None or bool(keep_mask[i])]
    if not idxs:
        return None

    seqs: list[np.ndarray] = []
    p_lens: list[int] = []
    for i in idxs:
        ps, pe = int(prompts.offsets[i]), int(prompts.offsets[i + 1])
        ts, te = int(targets.offsets[i]), int(targets.offsets[i + 1])
        p_arr = prompts.data[ps:pe].astype(np.int64)
        t_arr = targets.data[ts:te].astype(np.int64)
        seq = np.concatenate([p_arr, t_arr, np.array([TOK_EOS], dtype=np.int64)])
        if seq.shape[0] > max_seq_len:
            overflow = seq.shape[0] - max_seq_len
            seq = seq[overflow:]
            p_len = max(0, int(p_arr.shape[0]) - overflow)
        else:
            p_len = int(p_arr.shape[0])
        seqs.append(seq)
        p_lens.append(p_len)

    max_t = max(s.shape[0] for s in seqs)
    if max_t < 2:
        return None

    inp = np.full((len(seqs), max_t - 1), TOK_PAD, dtype=np.int64)
    lbl = np.full((len(seqs), max_t - 1), -100, dtype=np.int64)
    for row, (seq, p_len) in enumerate(zip(seqs, p_lens)):
        L = seq.shape[0]
        inp[row, : L - 1] = seq[:-1]
        # Next-token labels only on target + EOS positions
        start = max(0, p_len - 1)
        lbl[row, start : L - 1] = seq[start + 1 :]
    if not np.any(lbl != -100):
        return None
    return torch.from_numpy(inp), torch.from_numpy(lbl)


class BaseTorchCausalLM(nn.Module):
    """Base interface for causal LM models supporting optional KV-cache inference."""

    max_len: int = 512

    def forward_logits(
        self,
        tokens: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        raise NotImplementedError


class TorchBaselineSolution(Solution):
    """
    End-to-end PyTorch CPU baseline harness:
    - Blind noisy-stream detection & verifier-filtered RLVR (uses env.verify_packed automatically)
    - Two-turn concatenation (env.is_two_turn)
    - Teacher-student bare self-distillation (env.get_distill_task)
    - AdamW + cosine LR schedule + grad clipping within CPU time budget
    - Fast batched KV-cached autoregressive decoding
    """

    def __init__(self, seed: int = 42, lr: float = 3e-3, batch_size: int = 32, max_seq_len: int = 256) -> None:
        self.seed = seed
        self.lr = lr
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.model: BaseTorchCausalLM | None = None

    def build_model(self) -> BaseTorchCausalLM:
        raise NotImplementedError

    def _ensure_model(self) -> BaseTorchCausalLM:
        if self.model is None:
            torch.manual_seed(self.seed)
            self.model = self.build_model()
            with torch.no_grad():
                if hasattr(self.model, "tok_emb"):
                    self.model.tok_emb.weight[259:].zero_()
        return self.model

    def _train_step(
        self,
        model: BaseTorchCausalLM,
        opt: torch.optim.Optimizer,
        inp: torch.Tensor,
        lbl: torch.Tensor,
    ) -> float:
        opt.zero_grad(set_to_none=True)
        logits, _ = model.forward_logits(inp, kv_caches=None, pos_offset=0)
        loss = F.cross_entropy(logits.reshape(-1, V_ALIGN), lbl.reshape(-1), ignore_index=-100)
        if not torch.isfinite(loss):
            return 0.0
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            if hasattr(model, "tok_emb"):
                model.tok_emb.weight[259:].zero_()
        return float(loss.item())

    def fit(self, env: ProblemEnv) -> None:
        configure_cpu_threads()
        model = self._ensure_model()
        model.train()

        t_cpu_start = time.process_time()
        t_wall_start = time.perf_counter()
        # Keep generous safety margin so we never trip TLE (1.5x guard in judge)
        cpu_budget = max(0.8, env.time_budget_sec * 0.88)
        wall_budget = max(1.5, env.time_budget_sec * 1.1)

        distill_task = env.get_distill_task()
        main_cpu_budget = cpu_budget * (0.72 if distill_task is not None else 1.0)

        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-2, betas=(0.9, 0.95))

        noisy_stream: bool | None = None
        replay_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        step = 0
        est_total_steps = max(40, int(main_cpu_budget * 18))

        while True:
            cpu_used = time.process_time() - t_cpu_start
            wall_used = time.perf_counter() - t_wall_start
            if cpu_used >= main_cpu_budget or wall_used >= wall_budget * (0.72 if distill_task else 1.0):
                break

            # Cosine LR decay with brief warmup
            progress = min(1.0, cpu_used / max(1e-3, main_cpu_budget))
            warmup = min(1.0, (step + 1) / 15.0)
            lr_now = self.lr * warmup * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            bsz = min(self.batch_size, env.max_train_samples - env.train_samples_used)
            if bsz <= 0:
                # Rehearse cached clean batches if quota exhausted while time remains
                if not replay_cache:
                    break
                inp, lbl = replay_cache[step % len(replay_cache)]
                self._train_step(model, opt, inp, lbl)
                step += 1
                continue

            try:
                batch = env.sample_train_packed(bsz, bucket_by_length=True)
            except QuotaExceeded:
                if not replay_cache:
                    break
                inp, lbl = replay_cache[step % len(replay_cache)]
                self._train_step(model, opt, inp, lbl)
                step += 1
                continue

            if env.is_two_turn:
                prompts = batch["prompts"].concat_with(batch["a1"], batch["obs"])
                targets = batch["a2"]
            else:
                prompts = batch["prompts"]
                targets = batch["targets"]

            keep_mask: np.ndarray | None = None
            # Blind noisy-stream probe on step 0 (costs only `bsz` verifier calls)
            if noisy_stream is None and env.verifier_calls_used + bsz <= env.max_verifier_calls:
                rewards, _ = env.verify_packed(batch["handles"], targets)
                noisy_stream = bool(float(np.mean(rewards)) < 0.95)
                if noisy_stream:
                    keep_mask = rewards >= 0.99
            elif noisy_stream and env.verifier_calls_used + bsz <= env.max_verifier_calls:
                rewards, _ = env.verify_packed(batch["handles"], targets)
                keep_mask = rewards >= 0.99
            elif noisy_stream:
                # Verifier budget spent: replay clean verified batches rather than corrupting weights!
                if replay_cache:
                    inp, lbl = replay_cache[step % len(replay_cache)]
                    self._train_step(model, opt, inp, lbl)
                    step += 1
                    continue

            packed = pack_sft_tensors(prompts, targets, max_seq_len=self.max_seq_len, keep_mask=keep_mask)
            if packed is None:
                continue
            inp, lbl = packed
            if noisy_stream and len(replay_cache) < 256:
                replay_cache.append((inp, lbl))
            self._train_step(model, opt, inp, lbl)
            step += 1

        # Phase 2: Blind teacher-student self-distillation (e.g. P06 bare request retention)
        if distill_task is not None and (time.process_time() - t_cpu_start) < cpu_budget * 0.96:
            self._run_distillation(model, opt, distill_task, env.max_new_bytes_hint, t_cpu_start, cpu_budget, t_wall_start, wall_budget)

    def _run_distillation(
        self,
        model: BaseTorchCausalLM,
        opt: torch.optim.Optimizer,
        distill_task: dict[str, Any],
        max_new_bytes: int,
        t_cpu_start: float,
        cpu_budget: float,
        t_wall_start: float,
        wall_budget: float,
    ) -> None:
        rule_prefix = distill_task["rule_prefix"]  # 1D uint8 array
        sample_bare = distill_task["sample_bare_packed"]
        max_bare = int(distill_task.get("max_bare_samples", 2400))
        used_bare = 0
        distill_cache: list[tuple[torch.Tensor, torch.Tensor]] = []

        for pg in opt.param_groups:
            pg["lr"] = self.lr * 0.3

        d_step = 0
        while (time.process_time() - t_cpu_start) < cpu_budget and (time.perf_counter() - t_wall_start) < wall_budget:
            bsz = min(24, max_bare - used_bare)
            if bsz > 0 and len(distill_cache) < 20:
                try:
                    bare_batch = sample_bare(bsz)
                except QuotaExceeded:
                    bsz = 0
                if bsz > 0:
                    used_bare += bsz
                    pref_batch = pack_byte_arrays([rule_prefix for _ in range(bsz)])
                    teacher_prompts = pref_batch.concat_with(bare_batch)
                    model.eval()
                    with torch.no_grad():
                        pseudo_targets = self._generate_packed(model, teacher_prompts, max_new_bytes=min(max_new_bytes, 48))
                    model.train()
                    packed = pack_sft_tensors(bare_batch, pseudo_targets, max_seq_len=self.max_seq_len)
                    if packed is not None:
                        distill_cache.append(packed)

            if not distill_cache:
                break
            inp, lbl = distill_cache[d_step % len(distill_cache)]
            self._train_step(model, opt, inp, lbl)
            d_step += 1

    def export_weights(self) -> dict[str, np.ndarray]:
        model = self._ensure_model()
        out: dict[str, np.ndarray] = {}
        for k, v in model.state_dict().items():
            # Skip non-learned sinusoidal buffers if they are deterministically recreated?
            # Include all state_dict parameters so load_weights is 100% self-contained!
            if k in dict(model.named_parameters()):
                out[k] = v.detach().cpu().numpy().astype(np.float32, copy=True)
        return out

    def load_weights(self, weights: dict[str, np.ndarray]) -> None:
        configure_cpu_threads()
        model = self._ensure_model()
        state = model.state_dict()
        for k, arr in weights.items():
            if k in state:
                state[k] = torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=state[k].dtype)
        model.load_state_dict(state, strict=False)
        model.eval()

    @torch.no_grad()
    def _generate_packed(
        self,
        model: BaseTorchCausalLM,
        prompts: PackedByteBatch,
        max_new_bytes: int,
    ) -> PackedByteBatch:
        bsz = prompts.batch_size
        if bsz == 0:
            return pack_byte_arrays([])

        max_ctx = max(16, model.max_len - max_new_bytes - 2)
        results: list[np.ndarray] = [np.empty(0, dtype=np.uint8) for _ in range(bsz)]

        # Group by exact prompt length inside micro-batches (prompts are already length-bucketed!)
        micro = 32
        i = 0
        while i < bsz:
            # Find contiguous chunk of similar lengths; exact-length chunks avoid all left/right pad masking issues
            first_len = min(int(prompts.offsets[i + 1] - prompts.offsets[i]), max_ctx)
            j = i + 1
            while j < bsz and (j - i) < micro:
                cur_len = min(int(prompts.offsets[j + 1] - prompts.offsets[j]), max_ctx)
                if cur_len != first_len:
                    break
                j += 1

            sub_n = j - i
            p_len = max(1, first_len)
            inp_np = np.full((sub_n, p_len), TOK_PAD, dtype=np.int64)
            for row, idx in enumerate(range(i, j)):
                s, e = int(prompts.offsets[idx]), int(prompts.offsets[idx + 1])
                arr = prompts.data[s:e]
                if arr.shape[0] > max_ctx:
                    arr = arr[-max_ctx:]
                if arr.shape[0] > 0:
                    inp_np[row, : arr.shape[0]] = arr.astype(np.int64)

            tokens = torch.from_numpy(inp_np)
            logits, kv_caches = model.forward_logits(tokens, kv_caches=None, pos_offset=0)
            next_tok = torch.argmax(logits[:, -1, :257], dim=-1)  # allow 0..255 + TOK_EOS(256)

            gen_lists: list[list[int]] = [[] for _ in range(sub_n)]
            finished = np.zeros(sub_n, dtype=np.bool_)
            pos = p_len

            for _step in range(max_new_bytes):
                nt_np = next_tok.numpy()
                for row in range(sub_n):
                    if finished[row]:
                        continue
                    tok_id = int(nt_np[row])
                    if tok_id == TOK_EOS or tok_id >= 256:
                        finished[row] = True
                    else:
                        gen_lists[row].append(tok_id)
                if np.all(finished) or pos >= model.max_len - 1:
                    break
                step_in = next_tok.unsqueeze(1)
                logits, kv_caches = model.forward_logits(step_in, kv_caches=kv_caches, pos_offset=pos)
                next_tok = torch.argmax(logits[:, -1, :257], dim=-1)
                pos += 1

            for row, idx in enumerate(range(i, j)):
                results[idx] = np.array(gen_lists[row], dtype=np.uint8)
            i = j

        return pack_byte_arrays(results)

    def predict_packed(self, prompts: PackedByteBatch, max_new_bytes: int) -> PackedByteBatch:
        model = self._ensure_model()
        model.eval()
        return self._generate_packed(model, prompts, max_new_bytes=max_new_bytes)
