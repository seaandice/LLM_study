"""选做实验：冻结原模型，在注意力层训练低秩增量。"""
import torch
from torch import nn
from model import MiniGPT
from train import RUNS, fit, score


class LoRA(nn.Module):
    def __init__(self, original, rank=4):
        super().__init__()
        self.original = original
        self.a = nn.Linear(original.in_features, rank, bias=False)
        self.b = nn.Linear(rank, original.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.original(x) + self.b(self.a(x))

    @torch.no_grad()
    def merge(self):
        self.original.weight.add_(self.b.weight @ self.a.weight)
        return self.original


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(3)
    model = MiniGPT()
    model.load_state_dict(torch.load(RUNS / "model.pt", weights_only=True))
    score(model, "new_test")
    model.requires_grad_(False)
    for block in model.blocks:
        block.attn.q = LoRA(block.attn.q)
        block.attn.kv = LoRA(block.attn.kv)
    fit(model, "new_train", 100, "LoRA")
    for block in model.blocks:
        block.attn.q = block.attn.q.merge()
        block.attn.kv = block.attn.kv.merge()
    torch.save(model.state_dict(), RUNS / "adapted.pt")
    score(model, "new_test")
    score(model, "test")
