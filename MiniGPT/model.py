"""第二课：两层 decoder-only Transformer。权重从随机值开始。"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from data import VOCAB


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.scale


def rotate(x, cos, sin):
    # RoPE：把每两个相邻特征当作一个平面坐标，按位置旋转。
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a*cos - b*sin, a*sin + b*cos), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, heads, kv_heads, context):
        super().__init__()
        self.h, self.g, self.k = heads, kv_heads, d // heads
        assert d % heads == 0 and heads % kv_heads == 0 and self.k % 2 == 0
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(d, 2 * kv_heads * self.k, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        freq = 10000 ** (-torch.arange(0, self.k, 2).float() / self.k)
        angles = torch.outer(torch.arange(context), freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.register_buffer("mask", torch.ones(context, context, dtype=torch.bool).tril(),
                             persistent=False)

    def forward(self, x, past=None):
        B, T, D = x.shape
        offset = 0 if past is None else past[0].size(2)
        end = offset + T
        if end > len(self.cos):
            raise ValueError("输入和输出总长度超出上下文窗口")
        cos, sin = self.cos[offset:end], self.sin[offset:end]
        q = self.q(x).view(B, T, self.h, self.k).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, self.g, self.k).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        cache = (k, v)
        # GQA：多个查询头共用一组键和值。
        k = k.repeat_interleave(self.h // self.g, dim=1)
        v = v.repeat_interleave(self.h // self.g, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.k)
        scores = scores.masked_fill(~self.mask[offset:end, :end], -torch.inf)
        weights = scores.softmax(dim=-1)
        y = (weights @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(y), cache


class Block(nn.Module):
    def __init__(self, d, heads, kv_heads, context):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = Attention(d, heads, kv_heads, context)
        self.up = nn.Linear(d, 4*d, bias=False)
        self.down = nn.Linear(2*d, d, bias=False)

    def forward(self, x, past=None):
        y, cache = self.attn(self.n1(x), past)
        x = x + y
        gate, value = self.up(self.n2(x)).chunk(2, -1)
        x = x + self.down(F.silu(gate) * value)  # SwiGLU 与第二条残差路径
        return x, cache


class MiniGPT(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, kv_heads=2, context=64):
        super().__init__()
        self.context = context
        self.emb = nn.Embedding(len(VOCAB), d)
        self.blocks = nn.ModuleList(Block(d, heads, kv_heads, context) for _ in range(layers))
        self.norm = RMSNorm(d)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.04)

    def forward(self, ids, past=None):
        x = self.emb(ids)
        cache = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if past is None else past[i])
            cache.append(kv)
        # 用嵌入矩阵充当输出层的权重，即权重绑定。
        logits = F.linear(self.norm(x), self.emb.weight)
        return logits, cache
