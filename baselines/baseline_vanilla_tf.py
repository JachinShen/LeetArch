"""Official Baseline 1: Vanilla Transformer (2017, Vaswani) — Post-LN + LayerNorm + Sinusoidal PE + ReLU."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines._torch_trainer import BaseTorchCausalLM, TorchBaselineSolution, V_ALIGN


def _build_sinusoidal_pe(max_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class _VanillaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, t, self.n_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=(kv_cache is None and t > 1))
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, t, d)
        # Classic 2017 Post-LN residual
        x = self.ln1(x + self.proj(attn_out))
        x = self.ln2(x + self.fc2(F.relu(self.fc1(x))))
        return x, new_cache


class _VanillaTransformerLM(BaseTorchCausalLM):
    def __init__(self, d_model: int = 128, n_layers: int = 3, n_heads: int = 4, d_ff: int = 384, max_len: int = 512) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.tok_emb = nn.Embedding(V_ALIGN, d_model)
        self.register_buffer("sin_pe", _build_sinusoidal_pe(max_len, d_model), persistent=False)
        self.blocks = nn.ModuleList([_VanillaBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])

    def forward_logits(
        self,
        tokens: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        t = tokens.shape[1]
        x = self.tok_emb(tokens) * math.sqrt(self.d_model) + self.sin_pe[pos_offset : pos_offset + t].unsqueeze(0)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            c = kv_caches[idx] if kv_caches is not None else None
            x, nc = blk(x, kv_cache=c)
            new_caches.append(nc)
        logits = F.linear(x, self.tok_emb.weight)
        return logits, new_caches


class Solution(TorchBaselineSolution):
    """2017 Vaswani Vanilla Transformer (~530K params, Post-LN + Sinusoidal PE + ReLU)."""

    def __init__(self) -> None:
        super().__init__(seed=2017, lr=2.5e-3, batch_size=32, max_seq_len=256)

    def build_model(self) -> BaseTorchCausalLM:
        return _VanillaTransformerLM(d_model=128, n_layers=3, n_heads=4, d_ff=384, max_len=512)
