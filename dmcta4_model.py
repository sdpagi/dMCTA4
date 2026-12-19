# -*- coding: utf-8 -*-
"""DMCTA-4: one embedding, one input sequence, one output; full-document query.

Differences from dmcta3:

  * one embedding table, tied to the output head (dmcta3 has two)
  * one conv encoder serving three roles (dmcta3 has two stacks): block
    summaries for the tree, fine-grained K/V for the readout, and local context
    for the document tokens
  * every query token scores ALL blocks and takes its own top-k, instead of one
    union shared by the whole answer stream and capped at four blocks. That cap
    is what kept coverage at 33280 tokens, 0.4% of an 8M document.
  * the tree's internal nodes are kept as a second, coarse K/V path, so the tree
    does real work instead of being an index. The two paths are concatenated
    into one K/V pool and read by a single attention, which avoids an
    online-softmax merge.
  * no `blk_attn`: it ran non-causal self-attention over the whole union, O(n^2),
    which is what blocked lifting the union cap.

The document never enters the L layers -- it goes through the conv once and is
served as K/V. That is what makes 8M feasible; running 8M tokens through L
block-attention layers would be ~10x the cost for a representation the conv
already provides locally.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from dmcta4_layers import RMSNorm, SwiGLU
from dmcta4_layers import LevelCell2, SelfAttn


@dataclass
class DMCTA4Config:
    vocab_size: int = 32000
    hidden_size: int = 768
    block_size: int = 512
    layers: int = 8
    n_heads: int = 12
    n_kv_heads: int = 4
    ffn: int = 2048
    route_heads: int = 8
    branch: int = 8
    max_levels: int = 16
    rms_eps: float = 1e-6
    dropout: float = 0.0
    center_blocks: bool = True
    parent_agg: str = "attn"
    tau: float = 1.0
    # strength of the per-token block bias added to the attention logits
    beta: float = 1.0
    # how many blocks each query token selects, and how many distinct blocks the
    # K/V pool may hold. The union of a 100-token answer stream's selections is
    # bounded by T_q * topk; capping it keeps the pool at a predictable size.
    topk_blocks: int = 8
    max_pool_blocks: int = 32
    # halo around a re-encoded block. The conv's receptive field is ~33 tokens,
    # so 64 reproduces the full-document features exactly.
    halo: int = 64
    # coarse path: 0 disables it and leaves the tree as a pure index
    coarse: bool = True
    # per-block self-attention refinement of the K/V pool. Checkpoints trained
    # before this existed have no `refine.*` tensors, so the loaders turn it off
    # for them rather than injecting random weights.
    block_refine: bool = True
    # add the raw token embedding to the K/V pool. The shared conv is trained by
    # a lossy pooling objective and does not preserve token identity; without
    # this residual the readout cannot decode a token it is already attending to.
    kv_embed_residual: bool = True
    # route the raw embedding into the KEY through its own projection. Measured:
    # with only the pool residual the key could not tell a value token from its
    # neighbour (q.K -247 diagonal vs -212 neighbours, 53% win rate), so the
    # diagonal was unlearnable. dmcta3 scores +585 vs +272 at 87%.
    k_identity: bool = False
    # concatenate the raw embedding to the K/V input instead of adding it, so
    # identity holds a fixed half of the key and value regardless of how large
    # the conv features grow. Measured: 80x norm gap, identity 1.2% of the K/V.
    concat_identity: bool = False
    # attention-weighted raw embedding added to the residual stream, bypassing
    # v_proj/o_proj, which were never trained on an identity-carrying K/V
    direct_embed: bool = False
    direct_init: float = 60.0
    # N(0,1) embedding, as dmcta3's read_embed was. std 0.02 left the trained
    # table at norm 0.70 against a residual stream of 28.2.
    embed_std: float = 1.0
    # "norm" reads normalised embedding rows in the head, "raw" reads the table
    # as it is with a fixed 1/sqrt(d). Both keep the logits O(1) at a table norm
    # of 27.7; they differ in whether row magnitudes reach the output.
    head_mode: str = "norm"
    logit_scale_init: float = 1.0
    # gain of the conv-input RMSNorm. Measured: 0.02 puts the conv's input at
    # norm 0.55, the scale its std-0.02 weights were fitted to, and the first
    # 150 steps are 3.4 nats better -- but by step 600 it is 0.31 nats worse
    # (8.968 against 8.653). The scale mismatch is real and it is not what makes
    # the pretraining slow.
    conv_in_scale: float = 1.0
    # carry each block's refined features into the next layer instead of
    # re-deriving them from the raw conv output every time. Measured: 61 of 61
    # repeat refine inputs were bit-identical across layers.
    carry_refine: bool = False
    chunk_encode_at: int = 131072


class ConvEncoder(nn.Module):
    """The single encoder. Depthwise 3-tap, pointwise, four dilated convs.

    ``causal`` matters for the query stream: with symmetric padding the last
    question token sees the answer tokens that follow it, which is a leak under
    teacher forcing and pad contamination under autoregressive decoding. That
    is what made dmcta4 score 4/8 teacher-forced and 0/8 autoregressive. The
    document stream has no such constraint -- the whole document is available.
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden_size
        self.dilations = (1, 2, 4, 8)
        self.tok_dw = nn.Conv1d(d, d, 3, padding=0, groups=d)
        self.tok_pw = nn.Conv1d(d, d, 1)
        self.ctx = nn.ModuleList([nn.Conv1d(d, d, 3, padding=0, dilation=di, groups=d)
                                  for di in self.dilations])
        self.ctx_pw = nn.Conv1d(d, d, 1)
        self.pool_w = nn.Linear(d, 1, bias=False)

    def _conv(self, conv, xt, dil, causal):
        pad = (conv.kernel_size[0] - 1) * dil
        xt = F.pad(xt, (pad, 0) if causal else (pad // 2, pad - pad // 2))
        return conv(xt)

    def forward(self, x, causal=False):
        xt = x.transpose(1, 2)
        xt = xt + F.silu(self.tok_pw(self._conv(self.tok_dw, xt, 1, causal)))
        for c, di in zip(self.ctx, self.dilations):
            xt = xt + F.silu(self._conv(c, xt, di, causal))
        xt = xt + F.silu(self.ctx_pw(xt))
        return xt.transpose(1, 2)

    def pool(self, feats, B):
        """Attention-pooled summaries, one per block. Returns [b, n, d]."""
        b, T, d = feats.shape
        n = max(1, T // B)
        z = feats[:, :n * B].reshape(b, n, B, d)
        attn = torch.softmax(self.pool_w(z).squeeze(-1), -1)
        return (attn.unsqueeze(-1) * z).sum(dim=2)


class BlockCrossAttn(nn.Module):
    """One attention over a K/V pool holding selected blocks and tree nodes.

    The per-token bias is what makes this MoBA-style: token t weights the blocks
    by its own query score, and a shared union cannot express that. It is soft
    rather than a hard mask so the attention-mass loss keeps a gradient.
    """

    def __init__(self, cfg):
        super().__init__()
        d, nh, nkv = cfg.hidden_size, cfg.n_heads, cfg.n_kv_heads
        hd = d // nh
        self.nh, self.nkv, self.hd = nh, nkv, hd
        self.n_rep = nh // nkv
        self.concat_identity = cfg.concat_identity
        # Concatenating rather than adding guarantees token identity a fixed
        # share of the key and value, whatever the conv features' magnitude
        # turns out to be. Measured on the trained model: the shared conv emits
        # features of norm 75.6 against embeddings of norm 0.94, an 80x gap, so
        # identity was 1.2% of the K/V and every additive fix -- pool residual,
        # k_identity, a direct residual-stream channel, even a forced one-hot
        # diagonal -- changed nothing. dmcta3's dedicated readout encoder sits at
        # 1.9x, identity 53%.
        kd = 2 * d if cfg.concat_identity else d
        vd = 2 * d if cfg.concat_identity else d
        self.q_proj = nn.Linear(d, nh * hd, bias=False)
        self.k_proj = nn.Linear(kd, nkv * hd, bias=False)
        self.v_proj = nn.Linear(vd, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nh * hd, d, bias=False)
        self.q_norm = RMSNorm(hd, cfg.rms_eps)
        self.k_norm = RMSNorm(hd, cfg.rms_eps)
        # identity channel for the key. `k_embed_scale` starts at 0 so a
        # checkpoint trained without it is unchanged at step 1, and the answer CE
        # decides how much identity the key needs.
        self.k_embed = nn.Linear(d, nkv * hd, bias=False)
        self.k_embed_scale = nn.Parameter(torch.zeros(1)) \
            if cfg.k_identity else None
        # normalises the embedding half of the concatenated K/V so the two
        # halves enter the projection at comparable magnitude
        self.kv_ln = RMSNorm(d, cfg.rms_eps) if cfg.concat_identity else None
        # Attention-weighted raw embedding added straight to the residual stream.
        # Measured: the value path emits the field name even with a perfect
        # diagonal, while the raw embedding decodes 3/3 through the head alone.
        # The scale starts at the measured parity ratio (o_proj output 45.0
        # against embedding 0.74) so the two paths enter at equal magnitude.
        self.direct_scale = nn.Parameter(torch.tensor(float(cfg.direct_init))) \
            if cfg.direct_embed else None

    def forward(self, x, kv, bias=None, want_att=False, copy_span=None,
                align_from=None, kv_embed=None):
        """x [b,T,d], kv [b,N,d], bias [b,T,N] additive, 0 = no preference.

        ``copy_span`` is the answer's token range in pool coordinates. Two
        masses come back: the span total, and the diagonal (answer position i
        attending to value token i). The span total alone is not enough -- the
        model satisfies it by piling weight anywhere inside the span, and the
        readout then emits the right tokens in the wrong places ('8元元元' for
        '4708元').

        ``kv_embed`` is the raw token embedding at each pool position. Measured
        on the trained model, the key could not tell a value token from its
        neighbour: q.K scored -247 at the diagonal against -212 at the
        neighbours, 53% win rate, so the diagonal was unlearnable and the
        readout could only emit the span as a bag. dmcta3 scores +585 against
        +272 with an 87% win rate, because its readout encoder gives every token
        an absolute position embedding. Adding the embedding to the key through
        its own projection -- rather than letting the context residual dilute it
        -- is the identity signal the key was missing.
        """
        b, t, _ = x.shape
        n = kv.shape[1]
        q = self.q_norm(self.q_proj(x).view(b, t, self.nh, self.hd)).transpose(1, 2)
        if self.concat_identity and kv_embed is not None:
            # both halves are RMS-normalised before the projection, so neither
            # can drown the other whatever the conv has grown to
            kvin = torch.cat([kv, self.kv_ln(kv_embed)], dim=-1)
        else:
            kvin = kv
        k = self.k_proj(kvin).view(b, n, self.nkv, self.hd)
        if kv_embed is not None and self.k_embed_scale is not None:
            k = k + self.k_embed_scale * self.k_embed(kv_embed).view(
                b, n, self.nkv, self.hd)
        k = self.k_norm(k)
        v = self.v_proj(kvin).view(b, n, self.nkv, self.hd)
        k = k.repeat_interleave(self.n_rep, dim=2).transpose(1, 2)
        v = v.repeat_interleave(self.n_rep, dim=2).transpose(1, 2)
        direct = self.direct_scale is not None and kv_embed is not None
        if want_att or copy_span is not None or direct:
            logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
            if bias is not None:
                logits = logits + bias.unsqueeze(1)
            att = logits.softmax(-1)
            out = att @ v
            res = self.o_proj(out.transpose(1, 2).reshape(b, t, -1))
            if direct:
                # The value path alone cannot decode a token: with attention
                # forced onto the diagonal it emits the field name
                # ('金额金额金额' for '7949元'), because v_proj/o_proj only ever
                # saw a K/V whose identity share was 1.2%. The raw embedding
                # decodes 3/3 on its own, so it bypasses the two broken
                # projections and joins the residual stream directly.
                res = res + self.direct_scale * (att.mean(1) @ kv_embed)
            mass = torch.zeros((), device=x.device)
            diag = torch.zeros((), device=x.device)
            stop = torch.zeros((), device=x.device)
            if copy_span is not None:
                cs, ce = copy_span
                if ce > cs:
                    mass = att[..., cs:ce].sum(-1).mean()
                if align_from is not None:
                    L = min(ce - cs, t - align_from)
                    if L > 0:
                        i = torch.arange(L, device=x.device)
                        diag = att[..., align_from + i, cs + i].mean()
                    # The position that must emit <|im_end|> is not supervised
                    # by the diagonal, and every remaining failure on a real
                    # file is one token too many or too few: the readout copies
                    # the first tokens and then either stops early or keeps
                    # going. This term says that position reads the value no
                    # more, so stopping becomes the locally correct act.
                    sp = align_from + (ce - cs)
                    if sp < t and ce > cs:
                        stop = att[..., sp, cs:ce].sum(-1).mean()
            return res, (att.mean(1) if want_att else None), mass, diag, stop
        mask = bias.unsqueeze(1).contiguous() if bias is not None else None
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        z = torch.zeros((), device=x.device)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, -1)), None, z, z, z


class BlockRefine(nn.Module):
    """Self-attention inside each block, per layer.

    dmcta3 refined the whole union with one non-causal attention, which is what
    let the readout build usable K/V -- but it is O(n^2) over the union and that
    is what blocked lifting the four-block cap. Refining each block separately
    keeps the cost at W * B^2, 30x cheaper at W=32, B=512, and still gives the
    block tokens a depth of representation before they are read.
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden_size
        self.ln1 = RMSNorm(d, cfg.rms_eps)
        self.attn = SelfAttn(cfg, causal=False)
        self.ln2 = RMSNorm(d, cfg.rms_eps)
        self.mlp = SwiGLU(d, cfg.ffn)

    def forward(self, x, W, B):
        """x [b, W*B, d] -> same shape, attention restricted to each block."""
        b, n, d = x.shape
        y = x.reshape(b * W, B, d)
        y = y + self.attn(self.ln1(y))
        y = y + self.mlp(self.ln2(y))
        return y.reshape(b, n, d)


class DMCTA4Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden_size
        self.block_refine = cfg.block_refine
        self.refine = BlockRefine(cfg)
        self.qa_ln1 = RMSNorm(d, cfg.rms_eps)
        self.qa_attn = SelfAttn(cfg, causal=True)
        self.qa_ln2 = RMSNorm(d, cfg.rms_eps)
        self.qa_cross = BlockCrossAttn(cfg)
        self.qa_ln3 = RMSNorm(d, cfg.rms_eps)
        self.qa_mlp = SwiGLU(d, cfg.ffn)

    def forward(self, h, kv, bias, W=0, B=0, copy_span=None, align_from=None,
                kv_embed=None):
        refined = None
        if W and self.block_refine:
            refined = self.refine(kv[:, :W * B], W, B)
            kv = torch.cat([refined, kv[:, W * B:]], 1)
        h = h + self.qa_attn(self.qa_ln1(h))
        cross, _att, mass, diag, stop = self.qa_cross(
            self.qa_ln2(h), kv, bias, False, copy_span, align_from, kv_embed)
        h = h + cross
        return h + self.qa_mlp(self.qa_ln3(h)), mass, diag, stop, refined


class DMCTA4Model(nn.Module):
    def __init__(self, cfg: DMCTA4Config):
        super().__init__()
        self.cfg = cfg
        self.grad_ckpt = False
        d = cfg.hidden_size
        # one table, tied to the head
        self.embed = nn.Embedding(cfg.vocab_size, d)
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight
        self.enc = ConvEncoder(cfg)
        self.cell = LevelCell2(d, cfg.route_heads, agg_mode=cfg.parent_agg,
                               branch=cfg.branch)
        # block-relative positions: an absolute table would need one entry per
        # document token, 8M of them at 8M context
        self.pos = nn.Embedding(cfg.block_size, d)
        self.qpos = nn.Embedding(4096, d)
        self.route_ln = RMSNorm(d, cfg.rms_eps)
        self.W_rq = nn.Linear(d, d, bias=False)
        self.node_ln = RMSNorm(d, cfg.rms_eps)
        # normalises the embedding before the conv, so the conv keeps the input
        # scale it was designed for while the table itself stays N(0,1). RMSNorm
        # alone does not do that: it normalises to RMS 1, which is a vector norm
        # of sqrt(d) = 27.7 -- the same magnitude as the table. The conv's
        # weights are std 0.02 and were fitted to inputs of norm 0.55, so the
        # gain starts at conv_in_scale to put the input back at that scale.
        self.in_ln = RMSNorm(d, cfg.rms_eps)
        self.layers = nn.ModuleList([DMCTA4Layer(cfg) for _ in range(cfg.layers)])
        self.ln_f = RMSNorm(d, cfg.rms_eps)
        # The head reads the table with its rows normalised, so the logit
        # magnitude no longer depends on the table's norm. Scaling the logits
        # instead throttled the whole head path: at 0.02 the effective learning
        # rate there was 2% and 8500 pretraining steps only moved the scale to
        # 0.06, leaving the loss at 6.4 where the first pretrain had reached 5.3.
        # Normalising at use decouples the two: the table keeps the N(0,1) norm
        # identity needs, and the logits start at std ~1 on their own.
        self.logit_scale = nn.Parameter(torch.ones(1))
        self._init()

    def _init(self):
        """std 0.02 everywhere except the embedding, which is N(0,1).

        The embedding was first initialised at std 0.02 as well, to stop the
        tied head from producing logits of std ~sqrt(768) and a first loss of
        314. That fixed the loss and broke the model: the trained table ended at
        norm 0.70 against a residual stream of 28.2, so identity was 2.5% of
        what the readout reads, and no additive or concatenated fix could reach
        it (measured: embedding added to the stream decodes exactly only from
        alpha 50 up). dmcta3's read_embed sits at norm 25.75 for the same reason
        this one should -- it was never scaled down.

        The logit explosion is handled where it belongs, by normalising the
        table's rows inside the head, not by shrinking the table or scaling the
        logits.
        """
        cfg = self.cfg
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                # the head shares its weight with the embedding; initialising it
                # here would overwrite the embedding's std with 0.02
                if mod is self.head:
                    continue
                nn.init.normal_(mod.weight, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, std=cfg.embed_std)
        # a tied head over N(0,1) embeddings gives logits of std ~sqrt(d) * ...
        # so start the scale where the logits are O(1); training moves it
        self.logit_scale.data.fill_(cfg.logit_scale_init)
        # the conv was fitted to inputs of norm 0.55 (std-0.02 embeddings); at a
        # table norm of 27.7 that means a gain of 0.02, not the 1.0 RMSNorm
        # defaults to. Measured: with the default the conv saw 31.5 instead of
        # 0.55, 57x its design scale, and pretraining ran 3.9 nats behind.
        self.in_ln.weight.data.fill_(cfg.conv_in_scale)
        rs = 0.02 / math.sqrt(2 * cfg.layers)
        for l in self.layers:
            nn.init.normal_(l.qa_cross.o_proj.weight, std=rs)
            nn.init.normal_(l.qa_mlp.down.weight, std=rs)

    # -- tree --------------------------------------------------------------
    def build_tree(self, blocks):
        """Returns (levels, nodes). `nodes` is every internal node vector, kept
        because it is the coarse K/V path; dmcta3 discarded it."""
        n = blocks.shape[0]
        B = self.cfg.branch
        if n == 1:
            return [], blocks
        if self.cfg.center_blocks:
            blocks = blocks - blocks.mean(0, keepdim=True)
        cap, needed = 1, 0
        while cap < n:
            cap *= B
            needed += 1
        if cap > n:
            pad = torch.zeros(cap - n, blocks.shape[1], device=blocks.device,
                              dtype=blocks.dtype)
            cur = torch.cat([blocks, pad], 0)
        else:
            cur = blocks
        real = torch.zeros(cap, dtype=torch.bool, device=blocks.device)
        real[:n] = True
        if self.cfg.max_levels < needed and not getattr(self, "_warned", False):
            self._warned = True
            warnings.warn(f"max_levels={self.cfg.max_levels} < needed {needed}",
                          RuntimeWarning)
        levels, nodes = [], []
        while cur.shape[0] >= B:
            g = cur.shape[0] // B
            parent, kn = self.cell.forward_children(cur.reshape(g, B, self.cfg.hidden_size))
            child_real = real.reshape(g, B)
            levels.append((kn, child_real))
            nodes.append(parent)
            cur = parent
            real = child_real.any(-1)
        return levels, torch.cat(nodes, 0) if nodes else blocks

    # -- encoding ----------------------------------------------------------
    def _conv_in(self, ids):
        """Embedding as the conv sees it.

        The table is N(0,1) so identity survives the K/V path and the head reads
        it at the scale it needs. The conv, though, was fitted to embeddings of
        norm 0.55: feeding it 27.7 changes its input scale 50x, and the
        pretraining loss ran 1.5 nats behind the first run at step 1000. The
        conv's input is normalised back to unit RMS, so each consumer of the
        table takes the scale it wants -- conv at unit RMS, identity at 27.7,
        logits through normalised rows.
        """
        return self.in_ln(self.embed(ids))

    def encode_stream(self, ids):
        """Conv over the query stream. Causal, or the answer leaks backwards."""
        return self.enc(self._conv_in(ids), causal=True)

    def _summarise_chunk(self, ids, keep):
        f = self.enc(self._conv_in(ids))
        return self.enc.pool(f[:, keep:], self.cfg.block_size)

    def encode_summaries(self, ids):
        """Conv over the document, keeping only pooled summaries.

        Per-token features are dropped, so memory stays flat at any length: an
        8M document would need 24.6 GB for them, which does not fit. The selected
        blocks are re-encoded on demand instead, and because the conv's receptive
        field is ~33 tokens a 64-token halo reproduces the full-document
        features exactly.

        The conv activations are the memory hog -- a 131072-token chunk holds
        about ten 403 MB tensors, roughly 4 GB, and backward needs them all.
        Checkpointing trades ~1.33x compute for that.
        """
        cfg = self.cfg
        B = cfg.block_size
        ckpt = self.grad_ckpt and self.training and torch.is_grad_enabled()
        if ids.shape[1] <= cfg.chunk_encode_at:
            if ckpt:
                return torch.utils.checkpoint.checkpoint(
                    self._summarise_chunk, ids, 0, use_reentrant=False)
            return self._summarise_chunk(ids, 0)
        chunk = (cfg.chunk_encode_at // B) * B
        out = []
        for start in range(0, ids.shape[1], chunk):
            lo = max(0, start - cfg.halo)
            hi = min(ids.shape[1], start + chunk)
            if ckpt:
                out.append(torch.utils.checkpoint.checkpoint(
                    self._summarise_chunk, ids[:, lo:hi], start - lo,
                    use_reentrant=False))
            else:
                out.append(self._summarise_chunk(ids[:, lo:hi], start - lo))
        return torch.cat(out, 1)

    def _encode_block(self, ids, h):
        f = self.enc(self._conv_in(ids))
        return f[:, h:h + self.cfg.block_size]

    def encode_blocks(self, doc_ids, blk):
        """One block's token features, with halo so the conv sees real context."""
        cfg = self.cfg
        B, h = cfg.block_size, cfg.halo
        st, en = blk * B - h, (blk + 1) * B + h
        T = doc_ids.shape[1]
        lo, hi = max(0, st), min(T, en)
        ids = doc_ids[:, lo:hi]
        left, right = lo - st, en - hi
        if left or right:
            ids = F.pad(ids, (left, right))
        if self.grad_ckpt and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._encode_block, ids, h,
                                                     use_reentrant=False)
        return self._encode_block(ids, h)

    # -- forward -----------------------------------------------------------
    def forward(self, doc_ids, question_ids, answer_ids, return_route=False,
                targets=None, copy_target=None):
        """doc_ids [b,Nd], question_ids [b,Nq], answer_ids [b,Na].

        They are one sequence to the embedding and the encoder; only the
        question/answer span enters the L layers.

        ``targets`` are the block indices holding the answer. top-k is discrete,
        so the route query gets no gradient from the selection itself; the route
        loss below is the only path, exactly as dmcta3 needed its MIL term.
        """
        cfg = self.cfg
        B = cfg.block_size
        b = doc_ids.shape[0]
        Nd, Nq, Na = doc_ids.shape[1], question_ids.shape[1], answer_ids.shape[1]
        if Nd % B:
            doc_ids = F.pad(doc_ids, (0, B - Nd % B))
            Nd = doc_ids.shape[1]

        s = self.encode_summaries(doc_ids)                        # [b, n, d]
        n = s.shape[1]
        _levels, nodes = self.build_tree(s[0])                    # [n_nodes, d]
        nodes = nodes.unsqueeze(0).expand(b, -1, -1)

        h = self.encode_stream(torch.cat([question_ids, answer_ids[:, :-1]], 1))
        h = h + self.qpos(torch.arange(h.shape[1], device=doc_ids.device))[None]

        pos = self.pos(torch.arange(B, device=doc_ids.device))
        cache: dict[int, torch.Tensor] = {}
        carry: dict[int, torch.Tensor] = {}
        route_log, scores, masses, diags, stops = [], [], [], [], []

        for l in range(cfg.layers):
            q = self.W_rq(self.route_ln(h))                        # [b, T, d]
            sc = torch.einsum("btd,bnd->btn", q, s) / math.sqrt(cfg.hidden_size) / cfg.tau
            scores.append(sc)
            k = min(cfg.topk_blocks, n)
            top = sc.topk(k, dim=-1).indices                       # [b, T, k]

            # the pool holds every block any token selected, capped.
            idx = torch.zeros(b, cfg.max_pool_blocks, dtype=torch.long, device=doc_ids.device)
            width = 0
            for i in range(b):
                u = torch.unique(top[i].reshape(-1))
                if u.numel() > cfg.max_pool_blocks:
                    u = u[sc[i].mean(0)[u].topk(cfg.max_pool_blocks).indices]
                width = max(width, u.numel())
                idx[i, :u.numel()] = u
            idx = idx[:, :max(width, 1)]
            slot = torch.full((b, n), -1, dtype=torch.long, device=doc_ids.device)
            slot.scatter_(1, idx, torch.arange(idx.shape[1], device=doc_ids.device)
                          .unsqueeze(0).expand(b, -1))
            sel = slot.unsqueeze(1).expand(-1, h.shape[1], -1).gather(2, top)

            # re-encode each distinct block once, reuse across layers
            # A block refined in an earlier layer keeps its refined features;
            # otherwise every layer restarts from the raw conv output. Measured
            # without the carry: 61 of 61 repeat refine inputs were bit-identical
            # across layers, so the 8 layers gave 8 single-round refinements of
            # the same tensor instead of 8 rounds of depth.
            parts, fresh = [], []
            for i in range(b):
                row, fr = [], []
                for j in idx[i].tolist():
                    if cfg.carry_refine and j in carry:
                        row.append(carry[j])
                        fr.append(False)
                    else:
                        if j not in cache:
                            cache[j] = self.encode_blocks(doc_ids[i:i + 1], j)[0]
                        row.append(cache[j])
                        fr.append(True)
                parts.append(torch.stack(row))
                fresh.append(fr)
            blocks = torch.stack(parts)                            # [b, W, B, d]
            # position, summary and embedding go on only the blocks that have
            # not been through a layer yet -- a carried block already has them
            tok = (idx.unsqueeze(-1) * B
                   + torch.arange(B, device=doc_ids.device)).reshape(b, -1)
            raw_embed = self.embed(torch.gather(doc_ids, 1, tok))
            bs = torch.gather(s, 1, idx.unsqueeze(-1).expand(-1, -1, cfg.hidden_size))
            add = pos[None, None] + bs.unsqueeze(2)
            if cfg.kv_embed_residual:
                # The shared conv is trained by the pooling objective, which is
                # lossy by design -- it has to compress 512 tokens into one
                # summary vector, so token identity is not what it preserves.
                add = add + raw_embed.reshape(b, -1, B, cfg.hidden_size)
            if cfg.carry_refine:
                fm = torch.tensor(fresh, device=doc_ids.device).view(b, -1, 1, 1)
                blocks = blocks + add * fm
            else:
                blocks = blocks + add
            blocks = blocks.reshape(b, -1, cfg.hidden_size)

            # Per-token block weighting as a SOFT additive bias, not a hard mask.
            # A hard mask gives the attention-mass loss no gradient: if the gold
            # block is outside a position's own top-k, its attention is forced to
            # zero there and so is the gradient, so the loss sits at 1.0 forever.
            # dmcta3 had no mask at all, only its alpha bias, which is why it
            # could learn 93-96% mass on the value. The pool is already fully
            # computed, so the soft form costs nothing extra.
            T = h.shape[1]
            alpha_blk = torch.softmax(sc, dim=-1)                  # [b, T, n]
            wsel = alpha_blk.gather(2, idx.unsqueeze(1).expand(-1, T, -1))
            bias = torch.log(wsel + 1e-9).repeat_interleave(B, 2) * cfg.beta
            if cfg.coarse:
                kv = torch.cat([blocks, self.node_ln(nodes)], 1)
                bias = torch.cat([bias, torch.zeros(b, T, nodes.shape[1],
                                                    device=doc_ids.device,
                                                    dtype=bias.dtype)], 2)
                # the key's identity channel has nothing to say about a tree
                # node, which summarises many tokens by construction
                kv_embed = torch.cat([raw_embed, torch.zeros(
                    b, nodes.shape[1], cfg.hidden_size, device=doc_ids.device,
                    dtype=raw_embed.dtype)], 1)
            else:
                kv = blocks
                kv_embed = raw_embed
            route_log.append((l, sel))
            # the answer's span in pool coordinates, for the attention-mass loss
            cspan = None
            if copy_target is not None:
                blk_t, off_t, len_t = copy_target
                hit = (idx == blk_t).nonzero()
                if hit.numel():
                    cspan = (int(hit[0, 1]) * B + off_t,
                             int(hit[0, 1]) * B + off_t + len_t)
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                h, mass, diag, stop, refined = torch.utils.checkpoint.checkpoint(
                    self.layers[l], h, kv, bias, idx.shape[1], B, cspan, Nq - 1,
                    kv_embed, use_reentrant=False)
            else:
                h, mass, diag, stop, refined = self.layers[l](
                    h, kv, bias, idx.shape[1], B, cspan, Nq - 1, kv_embed)
            if cfg.carry_refine and refined is not None:
                for i in range(b):
                    for jj, j in enumerate(idx[i].tolist()):
                        carry[j] = refined[i, jj * B:(jj + 1) * B]
            if cspan is not None:
                masses.append(mass)
                diags.append(diag)
                stops.append(stop)

        # Two ways to keep the logits O(1) without shrinking the table:
        #   norm  read normalised rows. The logit magnitude is set by
        #         logit_scale alone, but the row magnitudes stop reaching the
        #         output, and in a tied embedding those encode token frequency.
        #   raw   read the table as it is, divided by sqrt(d). Magnitudes are
        #         kept; the fixed divisor throttles the head's gradient the same
        #         way a small learnable scale did, except Adam's per-parameter
        #         normalisation absorbs a constant factor.
        if cfg.head_mode == "raw":
            logits = (F.linear(self.ln_f(h), self.embed.weight)
                      * (self.logit_scale / math.sqrt(cfg.hidden_size)))
        else:
            wn = F.normalize(self.embed.weight, dim=-1)
            logits = F.linear(self.ln_f(h), wn) * self.logit_scale
        logits = logits[:, Nq - 1:Nq - 1 + Na, :]
        if not return_route:
            return logits
        rl = None
        if targets is not None:
            # CE over every block at the answer positions: the gold block should
            # score high wherever the answer is being generated, so its top-k
            # contains it. This is the only gradient W_rq receives.
            terms = []
            for sc in scores:
                p = torch.log_softmax(sc[:, Nq - 1:Nq - 1 + Na, :], -1)
                for t in targets:
                    terms.append(-p[:, :, int(t)].mean())
            rl = torch.stack(terms).mean()
        return logits, {"route_log": route_log, "n_blocks": n,
                        "pool_blocks": idx.shape[1], "nodes": nodes.shape[1],
                        "pool_idx": idx, "route_loss": rl, "scores": scores,
                        "has_span": len(masses) > 0, "diags": diags, "stops": stops,
                        "masses": masses}
