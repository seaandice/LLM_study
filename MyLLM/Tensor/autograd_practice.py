# ========================================
# 自动求导实验
# ========================================

import torch

# 输入数据
x = torch.tensor(10.0)

# 真实值
target = torch.tensor(10.0)

# 初始化权重
weight = torch.tensor(
    0.8,
    requires_grad=True
)

# 初始化偏置
bias = torch.tensor(
    0.5,
    requires_grad=True
)
# ========================================
# 前向传播
# ========================================

prediction = weight * x + bias

error = prediction - target

loss = 0.5 * error ** 2

print("预测值:", prediction.item())

print("误差:", error.item())

print("损失:", loss.item())

# ========================================
# 手动计算梯度
# ========================================

manual_weight_grad = error.item() * x.item()

manual_bias_grad = error.item()

print("手动计算权重梯度:", manual_weight_grad)

print("手动计算偏置梯度:", manual_bias_grad)

# ========================================
# 自动求导
# ========================================

loss.backward()

auto_weight_grad = weight.grad.item()

auto_bias_grad = bias.grad.item()

print("自动计算权重梯度:", auto_weight_grad)

print("自动计算偏置梯度:", auto_bias_grad)

# ========================================
# 对比两种梯度计算方法
# ========================================

weight_error = abs(
    manual_weight_grad - auto_weight_grad
)

bias_error = abs(
    manual_bias_grad - auto_bias_grad
)

print("权重梯度计算误差:", weight_error)

print("偏置梯度计算误差:", bias_error)

# ========================================
# 自动化验证
# ========================================

assert weight_error < 1e-6, "权重梯度计算错误"

assert bias_error < 1e-6, "偏置梯度计算错误"

print("自动求导验证通过")

# ========================================
# 实验2.1：检查当前梯度
# ========================================

print("\n========== 第一次反向传播 ==========")

print("当前权重梯度:", weight.grad.item())

print("当前偏置梯度:", bias.grad.item())

# ========================================
# 实验2.2：不清零梯度
# ========================================

prediction = weight * x + bias

error = prediction - target

loss = 0.5 * error ** 2

loss.backward()

print("\n========== 第二次反向传播 ==========")

print("累积后的权重梯度:", weight.grad.item())

print("累积后的偏置梯度:", bias.grad.item())

# ========================================
# 实验2.3：梯度清零
# ========================================

weight_before = weight.item()

bias_before = bias.item()

weight.grad = None

bias.grad = None

print("\n========== 梯度清零 ==========")

print("权重梯度:", weight.grad)

print("偏置梯度:", bias.grad)

print("当前权重:", weight.item())

print("当前偏置:", bias.item())

# ========================================
# 实验2.4：清零后重新计算梯度
# ========================================

prediction = weight * x + bias

error = prediction - target

loss = 0.5 * error ** 2

loss.backward()
print("\n========== 清零后反向传播 ==========")

print("权重梯度:", weight.grad.item())

print("偏置梯度:", bias.grad.item())

# ========================================
# 实验2.5：自动化验证
# ========================================

# 验证重新计算后的梯度

assert abs(weight.grad.item() + 15) < 1e-6, \
    "权重梯度错误"

assert abs(bias.grad.item() + 1.5) < 1e-6, \
    "偏置梯度错误"


# 验证清零没有改变参数

assert weight.item() == weight_before, \
    "权重发生了意外变化"

assert bias.item() == bias_before, \
    "偏置发生了意外变化"


print("梯度累积与清零实验验证通过")

