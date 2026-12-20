"""Official Baseline 4: Qwen3 / Gemma-3 Style (2025) — RMSNorm + QK-Norm + Alternating SWA/Global + RoPE + GQA + SwiGLU."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines._torch_trainer import (
    BaseTorchCausalLM,
    RMSNorm,
    TorchBaselineSolution,
    V_ALIGN,
    apply_rope,
    precompute_rope,
)


class _ModernQKNormBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        swa_window: int | None = None,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.swa_window = swa_window

        self.norm1 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, t, d = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.wq(h).view(bsz, t, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.wk(h).view(bsz, t, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.wv(h).view(bsz, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin, pos_offset=pos_offset)
        k = apply_rope(k, cos, sin, pos_offset=pos_offset)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
            if self.swa_window is not None and k.shape[2] > self.swa_window:
                k = k[:, :, -self.swa_window :, :]
                v = v[:, :, -self.swa_window :, :]
        new_cache = (k, v)

        if self.n_rep > 1:
            k_rep = k.repeat_interleave(self.n_rep, dim=1)
            v_rep = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_rep, v_rep = k, v

        if kv_cache is None and t > 1 and self.swa_window is not None:
            # Causal sliding-window mask
            idx = torch.arange(t, device=x.device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)
            allowed = (diff >= 0) & (diff < self.swa_window)
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=allowed)
        else:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=(kv_cache is None and t > 1))

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, t, d)
        x = x + self.wo(attn_out)

        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, new_cache


class _ModernQKNormLM(BaseTorchCausalLM):
    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        d_ff: int = 320,
        swa_window: int = 64,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.tok_emb = nn.Embedding(V_ALIGN, d_model)
        cos, sin = precompute_rope(max_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        # Alternating local SWA (layers 0, 2) and global attention (layer 1)
        self.blocks = nn.ModuleList(
            [
                _ModernQKNormBlock(
                    d_model,
                    n_heads,
                    n_kv_heads,
                    d_ff,
                    swa_window=swa_window if (i % 2 == 0) else None,
                )
                for i in range(n_layers)
            ]
        )
        self.norm_f = RMSNorm(d_model)

    def forward_logits(
        self,
        tokens: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.tok_emb(tokens)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            c = kv_caches[idx] if kv_caches is not None else None
            x, nc = blk(x, self.rope_cos, self.rope_sin, kv_cache=c, pos_offset=pos_offset)
            new_caches.append(nc)
        x = self.norm_f(x)
        logits = F.linear(x, self.tok_emb.weight)
        return logits, new_caches


class Solution(TorchBaselineSolution):
    """2025 Qwen3 / Gemma-3 Style (~550K params, RMSNorm + QK-Norm + SWA/Global + RoPE + GQA + SwiGLU)."""

    def __init__(self) -> None:
        super().__init__(seed=2025, lr=3e-3, batch_size=32, max_seq_len=256)

    def build_model(self) -> BaseTorchCausalLM:
        return _ModernQKNormLM(d_model=128, n_layers=3, n_heads=4, n_kv_heads=2, d_ff=320, swa_window=64, max_len=512)
