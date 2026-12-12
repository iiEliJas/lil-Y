"""Small decoder: pre-RMSNorm, RoPE, SwiGLU, tied embeddings and causal attention.

An educational PyTorch implementation, inspired by Karpathy's micro/nanoGPT and
CS336's component-based approach; not compatible with pretrained model weights.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from components import RMSNorm, rotate

_ACTIVATIONS = {"silu": F.silu, "gelu": F.gelu}


@dataclass(frozen=True)
class Config:
    vocab_size: int
    context: int = 128
    layers: int = 4
    heads: int = 4
    width: int = 128
    activation: str = "silu"
    kv_heads: int = 0
    ffn_hidden: int = 0

    def __post_init__(self):
        if min(self.vocab_size, self.context, self.layers, self.heads, self.width) < 1:
            raise ValueError("All model dimensions must be positive")
        if self.width % self.heads or (self.width // self.heads) % 2:
            raise ValueError("width must divide into heads with even head dimensions for RoPE")
        if self.activation not in ("silu", "gelu"):
            raise ValueError("Supported activations: silu, gelu")
        if self.kv_heads < 0:
            raise ValueError("kv_heads must be nonnegative")
        if self.kv_heads and self.heads % self.kv_heads:
            raise ValueError("heads must be divisible by kv_heads")
        if self.ffn_hidden < 0:
            raise ValueError("ffn_hidden must be nonnegative")

    @property
    def effective_kv_heads(self):
        """KV heads actually used; 0 keeps the supplied multi-head default."""
        return self.kv_heads or self.heads

    @property
    def head_dim(self):
        return self.width // self.heads

    @property
    def ffn_hidden_size(self):
        """Configured FFN width; 0 keeps the supplied formula."""
        return self.ffn_hidden or 64 * math.ceil((8 * self.width / 3) / 64)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.kv_heads = config.effective_kv_heads
        self.head_dim = config.head_dim
        self.groups = self.heads // self.kv_heads
        kv_width = self.kv_heads * self.head_dim
        self.qkv = nn.Linear(config.width, config.width + 2 * kv_width, bias=False)
        self.out = nn.Linear(config.width, config.width, bias=False)
        # True strictly above the diagonal: query i may not read key j > i.
        self.register_buffer(
            "causal",
            torch.triu(torch.ones(config.context, config.context, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

    def forward(self, x, cos, sin):
        """Causal attention. x is [B, T, C]; return [B, T, C].

        Project Q/K/V, split Q into query heads and K/V into KV heads, apply
        rotate to Q and K, repeat K/V across query groups, calculate scaled
        attention scores, mask future positions, normalize with softmax,
        combine values, merge heads and apply self.out. cos/sin contain
        positions up to the configured maximum context. See assignment.md for
        exact shapes, scaling and mask direction.
        """
        B, T, C = x.shape
        D = self.head_dim
        kv_width = self.kv_heads * D

        q, k, v = self.qkv(x).split((C, kv_width, kv_width), dim=-1)
        q = q.view(B, T, self.heads, D).transpose(1, 2)  # [B, H, T, D]
        k = k.view(B, T, self.kv_heads, D).transpose(1, 2)  # [B, K, T, D]
        v = v.view(B, T, self.kv_heads, D).transpose(1, 2)  # [B, K, T, D]

        q = rotate(q, cos[:T], sin[:T])  # [B, H, T, D]
        k = rotate(k, cos[:T], sin[:T])  # [B, K, T, D]

        if self.kv_heads != self.heads:
            # Query head h reads KV head h // groups
            # repeat keeps that order.
            k = k.repeat_interleave(self.groups, dim=1)  # [B, H, T, D]
            v = v.repeat_interleave(self.groups, dim=1)  # [B, H, T, D]

        scores = q @ k.transpose(-2, -1) / math.sqrt(D)  # [B, H, T, T]
        scores = scores.masked_fill(self.causal[:T, :T], float("-inf"))
        weights = scores.float().softmax(-1).to(v.dtype)  # [B, H, T, T]
        attended = weights @ v  # [B, H, T, D]

        merged = attended.transpose(1, 2).reshape(B, T, C)  # [B, T, C]
        return self.out(merged)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation = config.activation
        self.act = _ACTIVATIONS[config.activation]
        self.attn_norm, self.ffn_norm = RMSNorm(config.width), RMSNorm(config.width)
        self.attn = Attention(config)
        hidden = config.ffn_hidden_size
        self.gate = nn.Linear(config.width, hidden, bias=False)
        self.up = nn.Linear(config.width, hidden, bias=False)
        self.down = nn.Linear(hidden, config.width, bias=False)

    def forward(self, x, cos, sin):
        """Transform one block: pre-norm attention, then a gated feed-forward."""
        x = x + self.attn(self.attn_norm(x), cos, sin)
        h = self.ffn_norm(x)
        return x + self.down(self.act(self.gate(h)) * self.up(h))


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        head_dim = config.head_dim
        angles = torch.outer(
            torch.arange(config.context).float(),
            10000.0 ** (-torch.arange(0, head_dim, 2).float() / head_dim),
        )
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        # Scale residual projections to keep initial residual updates small at depth.
        for block in self.blocks:
            for projection in (block.attn.out, block.down):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * config.layers))

    def forward(self, ids, targets=None):
        """Token IDs -> logits and optional next-token loss.

        ids: integer [B, T], 1 <= T <= context.
        targets: optional integer [B, T]; -100 means ignore this target.
        Return (logits [B, T, vocab_size], scalar loss or None).
        The caller already shifts the targets; do not shift them again.
        """
        if ids.ndim != 2:
            raise ValueError(f"ids must be [B, T], got {tuple(ids.shape)}")
        T = ids.shape[1]
        if not 1 <= T <= self.config.context:
            raise ValueError(f"sequence length must be in [1, {self.config.context}], got {T}")
        if targets is not None and targets.shape != ids.shape:
            raise ValueError(
                f"targets must match ids {tuple(ids.shape)}, got {tuple(targets.shape)}"
            )

        x = self.embedding(ids)  # [B, T, C]
        cos, sin = self.cos[:T], self.sin[:T]
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.norm(x)
        logits = F.linear(x, self.embedding.weight)  # [B, T, vocab], tied weights

        if targets is None:
            return logits, None
        loss = F.cross_entropy(
            logits.float().reshape(-1, self.config.vocab_size),
            targets.reshape(-1),
            ignore_index=-100,
        )
        return logits, loss

    @torch.no_grad()
    def generate(self, ids, count, temperature=0.8, top_k=40, stop=None):
        if not ids or count < 0 or temperature < 0 or top_k < 0:
            raise ValueError("Need a nonempty prompt and nonnegative sampling arguments")
        self.eval()
        tokens = torch.tensor([ids], device=self.embedding.weight.device)
        for _ in range(count):
            logits = self(tokens[:, -self.config.context :])[0][:, -1].float()
            if temperature == 0:
                next_id = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    cutoff = logits.topk(min(top_k, logits.shape[-1])).values[:, -1:]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                next_id = torch.multinomial(logits.softmax(-1), 1)
            tokens = torch.cat((tokens, next_id), dim=1)
            if next_id.item() == stop:
                break
        return tokens[0].tolist()
