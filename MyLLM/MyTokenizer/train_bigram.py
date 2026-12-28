import torch
import torch.nn.functional as F

from bigram import BigramLanguageModel
from dataloader import create_dataloaders

tokenizer, train_loader, val_loader = create_dataloaders(
    block_size=4,
    batch_size=3,
    shuffle_train=False
)

vocab_size = tokenizer.vocab_size()

x, y = next(iter(train_loader))

print("词表大小:", vocab_size)
print("输入数据:", x)
print("正确答案:", y)

model = BigramLanguageModel(vocab_size)

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.5
)

def batch_loss(logits, targets):

    return F.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1)
    )

# 开启训练模式
model.train()

# 第一步：梯度清零
optimizer.zero_grad()

# 第二步：前向传播
logits = model(x)

# 第三步：计算损失
loss = batch_loss(logits, y)

# 第四步：反向传播
loss.backward()

# 第五步：更新模型参数
optimizer.step()


with torch.no_grad():

    new_logits = model(x)

    new_loss = batch_loss(new_logits, y)

    target_id = y[0, 0].item()

    before = logits[0, 0].softmax(
        dim=-1
    )[target_id].item()

    after = new_logits[0, 0].softmax(
        dim=-1
    )[target_id].item()

print(f"训练前损失: {loss.item():.6f}")

print(f"训练后损失: {new_loss.item():.6f}")

print(f"训练前 我→喜 概率: {before:.4%}")

print(f"训练后 我→喜 概率: {after:.4%}")


