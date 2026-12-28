# ========================================
# 模块一：准备训练数据
# ========================================

import torch

# 输入数据
x = torch.tensor(10.0)

# 真实值
target = torch.tensor(10.0)

print("输入数据:", x.item())

print("真实值:", target.item())


# ========================================
# 模块二：初始化模型参数
# ========================================

weight = torch.tensor(
    0.8,
    requires_grad=True
)

bias = torch.tensor(
    0.5,
    requires_grad=True
)

print("初始权重:", weight.item())

print("初始偏置:", bias.item())
# ========================================
# 模块三：设置训练配置
# ========================================

# 学习率
learning_rate = 0.01

# 目标损失
target_loss = 1e-7

# 最大参数更新次数
max_steps = 200

# 保存训练损失
loss_history = []

# ========================================
# 模块四：创建优化器
# ========================================

optimizer = torch.optim.SGD(
    [weight, bias],
    lr=learning_rate
)

# ========================================
# 模块五：模型训练循环
# ========================================

for step in range(max_steps + 1):

    # 清除历史梯度
    optimizer.zero_grad()
        # 前向传播
    prediction = weight * x + bias

    # 计算误差
    error = prediction - target

    # 计算平方损失
    loss = 0.5 * error ** 2
        # 保存当前损失
    loss_history.append(loss.item())

    # 输出训练状态
    print(f"\n========== 已更新 {step} 次 ==========")

    print("当前权重:", weight.item())

    print("当前偏置:", bias.item())

    print("预测结果:", prediction.item())

    print("当前损失:", loss.item())
        # 判断是否达到目标损失
    if loss.item() < target_loss:

        print("损失已达到目标，停止训练")

        break

    # 判断是否达到最大更新次数
    if step == max_steps:

        print("已达到最大更新次数，停止训练")

        break
        # 自动计算梯度
    loss.backward()

    print("权重梯度:", weight.grad.item())

    print("偏置梯度:", bias.grad.item())

        # 更新模型参数
    optimizer.step()
# ========================================
# 模块六：输出最终训练结果
# ========================================

print("\n========== 训练结束 ==========")

print("参数更新次数:", len(loss_history) - 1)

print("损失记录次数:", len(loss_history))

print("最终权重:", weight.item())

print("最终偏置:", bias.item())

print("最终预测值:", prediction.item())

print("初始损失:", loss_history[0])

print("最终损失:", loss_history[-1])

print("全部损失记录:", loss_history)
# ========================================
# 模块七：自动化验证
# ========================================

# 检查损失是否下降
assert loss_history[-1] < loss_history[0], \
    "训练损失没有下降"

# 检查是否达到目标损失
assert loss_history[-1] < target_loss, \
    "没有达到目标损失"

# 检查参数是否发生变化
assert abs(weight.item() - 0.8) > 1e-6, \
    "权重没有发生变化"

assert abs(bias.item() - 0.5) > 1e-6, \
    "偏置没有发生变化"

print("线性回归训练验证通过")

