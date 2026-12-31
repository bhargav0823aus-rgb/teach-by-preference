"""A small GPT that writes one word piece at a time. I build it part by part in building-a-transformer-by-hand.

The part that matters here is the cache. It keeps what the model worked out about earlier words, so that adding one
word costs one step and not a fresh read of the whole text. It can also be cut back, which speculative decoding needs.
"""
import math

import torch
from torch import nn


class Norm(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6) * self.scale


def turn(x, start):
    """Mark each position by rotating its numbers. Attention then depends on how far apart two words are."""
    t, d = x.shape[-2:]
    angle = torch.arange(start, start + t, device=x.device)[:, None] / 10000 ** (torch.arange(0, d, 2, device=x.device) / d)
    cos, sin, a, b = angle.cos().to(x.dtype), angle.sin().to(x.dtype), x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, size, heads, drop):
        super().__init__()
        self.heads, self.norm1, self.norm2, self.drop = heads, Norm(size), Norm(size), nn.Dropout(drop)
        self.asks, self.join = nn.Parameter(torch.randn(size, 3 * size) * 0.02), nn.Parameter(torch.randn(size, size) * 0.02)
        self.up, self.down = nn.Parameter(torch.randn(size, 4 * size) * 0.02), nn.Parameter(torch.randn(4 * size, size) * 0.02)

    def forward(self, x, cache=None):
        n, t, d = x.shape
        q, k, v = (p.view(n, t, self.heads, d // self.heads).transpose(1, 2) for p in (self.norm1(x) @ self.asks).chunk(3, -1))
        past = cache["k"].shape[2] if cache else 0
        q, k = turn(q, past), turn(k, past)
        if cache is not None:
            if cache:
                k, v = torch.cat((cache["k"], k), 2), torch.cat((cache["v"], v), 2)
            cache["k"], cache["v"] = k, v
        scores = q @ k.transpose(-2, -1) / math.sqrt(d // self.heads)
        seen = torch.ones(t, past + t, dtype=torch.bool, device=x.device).tril(past)  # never look ahead
        y = scores.masked_fill(~seen, float("-inf")).softmax(-1) @ v
        x = x + self.drop(y.transpose(1, 2).reshape(n, t, d) @ self.join)
        return x + self.drop(torch.nn.functional.gelu(self.norm2(x) @ self.up) @ self.down)


class GPT(nn.Module):
    def __init__(self, vocab, size=384, layers=6, heads=6, longest=256, drop=0.0):
        super().__init__()
        self.settings = dict(vocab=vocab, size=size, layers=layers, heads=heads, longest=longest, drop=drop)
        self.words, self.longest = nn.Parameter(torch.randn(vocab, size) * 0.02), longest
        self.blocks, self.norm = nn.ModuleList(Block(size, heads, drop) for _ in range(layers)), Norm(size)
        for b in self.blocks:
            b.join.data /= math.sqrt(2 * layers)
            b.down.data /= math.sqrt(2 * layers)

    def forward(self, ids, caches=None):
        x = self.words[ids]
        for i, block in enumerate(self.blocks):
            x = block(x, None if caches is None else caches[i])
        return self.norm(x) @ self.words.T

    def new_caches(self):
        return [{} for _ in self.blocks]
