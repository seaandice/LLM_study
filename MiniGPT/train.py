"""第三课：先学习整段文本，再集中学习回答。"""
from pathlib import Path
import torch
from torch.nn import functional as F
from data import DATA, batches
from model import MiniGPT

RUNS = Path(__file__).resolve().parent / "runs"


@torch.no_grad()
def score(model, split):
    # 因果掩码确保看不到未来。所有位置同时正确等价于贪心生成整条回答正确。
    x, _, target = batches(DATA[split])
    correct = 0
    for inputs, labels in zip(x.split(64), target.split(64)):
        logits, _ = model(inputs)
        ok = (logits.argmax(-1) == labels) | (labels == -100)
        correct += ok.all(1).sum().item()
    print(split, f"整条匹配 {correct}/{len(x)}")
    return correct


def fit(model, split, steps, name, answer_only=True, lr=0.003):
    x, whole, answer = batches(DATA[split])
    y = answer if answer_only else whole
    params = [p for p in model.parameters() if p.requires_grad]
    print(name, "可训练参数", sum(p.numel() for p in params))
    optimizer = torch.optim.AdamW(params, lr=lr)
    for step in range(1, steps + 1):
        idx = torch.randint(len(x), (32,))
        logits, _ = model(x[idx])                   # 前向传播
        loss = F.cross_entropy(logits.flatten(0, 1), y[idx].flatten(), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                             # 反向传播
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()                            # 更新权重
        if step == 1 or step % 100 == 0 or step == steps:
            print(step, "小批量损失", round(loss.item(), 5))


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(3)
    RUNS.mkdir(exist_ok=True)
    model = MiniGPT()
    score(model, "valid")
    fit(model, "train", 250, "全序列训练", answer_only=False)
    torch.save(model.state_dict(), RUNS / "base.pt")
    score(model, "valid")
    fit(model, "train", 350, "回答微调", lr=0.001)
    torch.save(model.state_dict(), RUNS / "model.pt")
    score(model, "valid")
    score(model, "test")
