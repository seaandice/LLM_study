# ========================================
# 模块一：导入需要的模块
# ========================================

import torch

import torch.nn.functional as F
# ========================================
# 模块二：准备词表和正确答案
# ========================================

vocab = ["我", "喜", "欢"]

target = torch.tensor([2], dtype=torch.long)

print("正确答案编号:", target.item())

print("正确答案文字:", vocab[target.item()])

# ========================================
# 模块三：创建模拟预测分数
# ========================================

logits = torch.tensor(
    [[1.0, 3.0, 2.0]],
    requires_grad=True
)

print("原始预测分数:", logits)

print("预测分数形状:", logits.shape)

print("正确答案形状:", target.shape)
# ========================================
# 模块四：计算预测概率
# ========================================

probabilities = torch.softmax(
    logits,
    dim=-1
)

print("预测概率:", probabilities)

print("概率总和:", probabilities.sum().item())
for index, char in enumerate(vocab):

    probability = probabilities[0, index].item()

    print(f"{char}的预测概率: {probability:.2%}")

predicted_id = logits.argmax(dim=-1)

predicted_char = vocab[predicted_id.item()]

print("模型预测:", predicted_char)

print("正确答案:", vocab[target.item()]) 

# ========================================
# 模块五：手动计算交叉熵
# ========================================

correct_probability = probabilities[
    0, target.item()
]

print("正确答案的概率:", correct_probability.item())

manual_loss = -torch.log(correct_probability)

print("手动计算交叉熵损失:", manual_loss.item())

# ========================================
# 模块六：PyTorch计算交叉熵
# ========================================

loss = F.cross_entropy(
    logits,
    target
)

print("PyTorch交叉熵损失:", loss.item())

loss_error = abs(
    manual_loss.item() - loss.item()
)

print("两种方法的计算误差:", loss_error)

assert loss_error < 1e-6, "交叉熵计算错误"

print("交叉熵计算验证通过")

# ========================================
# 模块七：提高正确答案分数
# ========================================

new_logits = torch.tensor([
    [1.0, 3.0, 4.0]
])
new_probabilities = torch.softmax(
    new_logits,
    dim=-1
)

print("修改后的预测概率:", new_probabilities)

new_loss = F.cross_entropy(
    new_logits,
    target
)

print("原始损失:", loss.item())

print("修改后的损失:", new_loss.item())

assert new_loss.item() < loss.item(), \
    "提高正确答案分数后损失没有下降"

print("损失下降验证通过")

# ========================================
# 模块八：交叉熵自动求导
# ========================================

loss.backward()

print("预测分数的梯度:", logits.grad)

one_hot_target = torch.tensor([
    [0.0, 0.0, 1.0]
])

manual_gradient = probabilities - one_hot_target

print("手动计算梯度:", manual_gradient)

assert torch.allclose(
    logits.grad,
    manual_gradient,
    atol=1e-6
), "交叉熵梯度计算错误"

print("交叉熵梯度验证通过")





