# -*- coding: utf-8 -*-
"""Building blocks dmcta4_model.py depends on.

Extracted from the training tree so the inference repo carries only what
the forward pass needs: RMSNorm, SwiGLU, the tree cell that builds the
coarse path, and the plain self-attention used inside a block.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return (self.weight * x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x)



class SwiGLU(nn.Module):
    def __init__(self, d, ffn):
        super().__init__()
        self.gate = nn.Linear(d, ffn, bias=False)
        self.up = nn.Linear(d, ffn, bias=False)
        self.down = nn.Linear(ffn, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))



class LevelCell2(nn.Module):
    """Tree cell split into a query-independent part and a scoring part.

    `forward_children` is what the tree build needs (parents and normalised
    keys). `score` is what a group walk needs. Splitting them is what makes
    "build the tree once, walk it per group" cheap.

    `branch` is the number of children per parent. The tree's discriminative
    power turned out to be a function of depth, not of document length: with a
    binary tree the gold leaf ranked 0 at depth 5 and 441/1024 at depth 10. A
    branch of 8 puts 8M tokens at depth 3.3 instead of 10.
    """

    def __init__(self, d=768, heads=8, agg_mode="max", branch=2):
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
        self.agg_mode = agg_mode
        self.branch = branch
        self.ln = nn.LayerNorm(d)
        self.agg = nn.Linear(branch * d, d, bias=False)
        self.out_ln = nn.LayerNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        # learned query-independent pooling over children. `max` was the fix
        # that stopped mean from diluting a needle, but over 8 children a single
        # outlier would dominate, so the wide tree gets a learned pool instead.
        self.pool_w = nn.Linear(d, 1, bias=False) if agg_mode == "attn" else None

    def forward_children(self, children):
        # children: [G, B, D]
        G, B, D = children.shape
        c = self.ln(children)
        agg = self.agg(c.reshape(G, B * D))
        if self.agg_mode == "max":
            pool = c.max(dim=1).values
        elif self.agg_mode == "mean":
            pool = c.mean(dim=1)
        else:
            w = torch.softmax(self.pool_w(c).squeeze(-1), dim=1)   # [G, B]
            pool = (w.unsqueeze(-1) * c).sum(dim=1)
        parent = self.out_ln(agg + pool)
        kh = self.wk(c).view(G, B, self.heads, self.hd)
        return parent, F.normalize(kh, dim=-1)

    def score(self, kn, q):
        # kn: [G, B, heads, hd] (normalised), q: [D]
        qh = F.normalize(self.wq(q).view(self.heads, self.hd), dim=-1)
        s = torch.einsum("hd,gchd->ghc", qh, kn) / math.sqrt(self.hd)
        return s.mean(dim=1) * 10.0  # [G,B]



class SelfAttn(nn.Module):
    def __init__(self, cfg, causal):
        super().__init__()
        d, nh, nkv = cfg.hidden_size, cfg.n_heads, cfg.n_kv_heads
        hd = d // nh
        self.nh, self.nkv, self.hd = nh, nkv, hd
        self.n_rep = nh // nkv
        self.causal = causal
        self.q_proj = nn.Linear(d, nh * hd, bias=False)
        self.k_proj = nn.Linear(d, nkv * hd, bias=False)
        self.v_proj = nn.Linear(d, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nh * hd, d, bias=False)
        self.q_norm = RMSNorm(hd, cfg.rms_eps)
        self.k_norm = RMSNorm(hd, cfg.rms_eps)
        self.dropout = cfg.dropout

    def q_of(self, x):
        b, t, _ = x.shape
        return self.q_norm(self.q_proj(x).view(b, t, self.nh, self.hd))

    def forward(self, x):
        b, t, _ = x.shape
        q = self.q_of(x).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, self.nkv, self.hd)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.nkv, self.hd).transpose(1, 2)
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)
        o = F.scaled_dot_product_attention(
            q, k, v, is_causal=self.causal,
            dropout_p=self.dropout if self.training else 0.0)
        return self.o_proj(o.transpose(1, 2).reshape(b, t, -1))


