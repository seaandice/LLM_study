# ========================================
# 模块一：导入模块
# ========================================

import torch

from torch import nn

import torch.nn.functional as F

from dataloader import create_dataloaders

# ========================================
# 模块二：创建 Bigram 语言模型
# ========================================

class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):

        # 初始化父类
        super().__init__()

        # 保存词表大小
        self.vocab_size = vocab_size

        # 创建可训练的参数矩阵
        self.embedding = nn.Embedding(
            vocab_size,
            vocab_size
        )

        # 将参数初始化为0，方便观察学习过程
        nn.init.zeros_(self.embedding.weight)

    # ========================================
    # 模块三：前向传播
    # ========================================

    def forward(self, x):

        # 根据输入编号查找预测分数
        logits = self.embedding(x)

        # 返回预测分数
        return logits
# ========================================
# 模块四：加载数据并创建模型
# ========================================

if __name__ == "__main__":

    # 创建数据加载器
    tokenizer, train_loader, val_loader = create_dataloaders(
        block_size=4,
        batch_size=3,
        shuffle_train=False
    )

    # 获取词表大小
    vocab_size = tokenizer.vocab_size()

    # 创建模型对象
    model = BigramLanguageModel(vocab_size)

    print("词表大小:", vocab_size)

    print("模型结构:", model)

    print("参数矩阵形状:", model.embedding.weight.shape)

    # ========================================
    # 模块五：统计模型参数
    # ========================================

    total_parameters = 0

    for parameter in model.parameters():

        total_parameters += parameter.numel()

    print("模型参数总数量:", total_parameters)

    # ========================================
    # 模块六：获取第一个训练批次
    # ========================================

    # 创建训练数据迭代器
    train_iterator = iter(train_loader)

    # 获取第一个批次
    x, y = next(train_iterator)

    print("\n========== 第一个训练批次 ==========")

    print("输入张量 X:", x)

    print("目标张量 Y:", y)

    print("输入张量形状:", x.shape)

    print("目标张量形状:", y.shape)

    print("输入数据类型:", x.dtype)

    # ========================================
    # 模块七：解码训练数据
    # ========================================

    print("\n========== 训练样本文字检查 ==========")

    # 遍历当前批次中的每一条样本
    for index in range(len(x)):

        # 解码输入数据
        input_text = tokenizer.decode(
            x[index].tolist()
        )

        # 解码目标数据
        target_text = tokenizer.decode(
            y[index].tolist()
        )

        print("\n样本编号:", index)

        print("输入文字:", input_text)

        print("目标文字:", target_text)
    # ========================================
    # 模块八：执行模型前向传播
    # ========================================

    # 将输入张量送入模型
    logits = model(x)

    print("\n========== 模型前向传播 ==========")

    print("输入张量形状:", x.shape)

    print("输出张量形状:", logits.shape)

    print("第一个位置的预测分数:", logits[0, 0])

    # ========================================
    # 模块九：检查预测张量的三个维度
    # ========================================

    batch_size, sequence_length, output_vocab_size = logits.shape

    print("\n========== 预测张量维度检查 ==========")

    print("批量大小 B:", batch_size)

    print("序列长度 T:", sequence_length)

    print("词表大小 V:", output_vocab_size)

    print("预测位置数量:", batch_size * sequence_length)

    print("预测分数总数量:", logits.numel())


    # ========================================
    # 模块十：逐层检查张量形状
    # ========================================

    print("\n========== 张量索引检查 ==========")

    # 全部预测结果
    print("全部样本形状:", logits.shape)

    # 第一条样本
    print("第一条样本形状:", logits[0].shape)

    # 第一条样本的第一个位置
    print("第一个位置形状:", logits[0, 0].shape)

    # 第一个位置的第二个候选字符
    print("单个预测分数形状:", logits[0, 0, 1].shape)


    # ========================================
    # 模块十一：检查正确答案的预测分数
    # ========================================

    # 获取第一个输入字符编号
    input_id = x[0, 0].item()

    # 获取正确答案编号
    target_id = y[0, 0].item()

    # 获取当前位置的35个预测分数
    scores = logits[0, 0]

    # 获取正确答案对应的分数
    target_score = scores[target_id]

    print("\n========== 正确答案检查 ==========")

    print("输入编号:", input_id)

    print("输入文字:", tokenizer.decode([input_id]))

    print("正确答案编号:", target_id)

    print("正确答案文字:", tokenizer.decode([target_id]))

    print("正确答案预测分数:", target_score.item())

        # ========================================
    # 模块十二：自动检查模型输出
    # ========================================

    # 检查输入与目标的形状
    assert x.shape == y.shape, "输入与目标形状不一致"

    # 检查输出张量维度
    assert logits.ndim == 3, "模型输出必须是三维张量"

    # 检查批次和序列长度
    assert logits.shape[:2] == x.shape, "输出与输入位置不一致"

    # 检查词表大小
    assert logits.shape[2] == vocab_size, "输出词表大小错误"

    # 检查输出是否存在无穷大或无效数值
    assert torch.isfinite(logits).all(), "预测分数存在异常"

    print("\n模型输出检查全部通过")

    # ========================================
    # 模块十三：计算预测概率
    # ========================================

    # 将原始预测分数转换成概率
    probabilities = torch.softmax(
        logits,
        dim=-1
    )

    print("\n========== 初始预测概率 ==========")

    print("概率张量形状:", probabilities.shape)

    print("第一个位置的预测概率:")

    print(probabilities[0, 0])

    # 计算每个预测位置的概率总和
    prob_sums = probabilities.sum(dim=-1)

    print("概率和的形状:", prob_sums.shape)

    print("第一个位置概率总和:", prob_sums[0, 0].item())

        # ========================================
    # 模块十四：手动计算交叉熵
    # ========================================

    # 获取正确答案对应的概率
    target_prob = probabilities[0, 0, target_id]

    # 手动计算单个位置的交叉熵损失
    first_loss = -torch.log(target_prob)

    print("\n========== 手动计算交叉熵 ==========")

    print("输入文字:", tokenizer.decode([input_id]))

    print("正确答案:", tokenizer.decode([target_id]))

    print(f"正确答案概率: {target_prob.item():.4%}")

    print(f"单个位置损失: {first_loss.item():.6f}")

    # ========================================
    # 模块十五：整理张量形状
    # ========================================

    # 整理预测分数
    flat_logits = logits.reshape(-1, vocab_size)

    # 整理正确答案
    flat_targets = y.reshape(-1)

    print("\n========== 张量形状整理 ==========")

    print("预测分数形状:", flat_logits.shape)

    print("正确答案形状:", flat_targets.shape)




        # ========================================
    # 模块十六：计算整体交叉熵损失
    # ========================================

    loss = F.cross_entropy(
        flat_logits,
        flat_targets
    )

    print("\n========== 整体交叉熵损失 ==========")

    print(f"初始交叉熵损失: {loss.item():.6f}")

    print("损失张量形状:", loss.shape)

    print("是否支持自动求导:", loss.requires_grad)


    # ========================================
    # 模块十七：验证初始计算结果
    # ========================================

    # 检查所有位置的概率总和
    assert torch.allclose(
        prob_sums,
        torch.ones_like(prob_sums)
    ), "概率总和不等于1"

    # 计算理论初始损失
    expected_loss = torch.log(
        logits.new_tensor(float(vocab_size))
    )

    # 比较实际损失与理论损失
    assert torch.allclose(
        loss,
        expected_loss,
        atol=1e-6,
        rtol=0
    ), "初始交叉熵损失计算错误"

    print("\n概率检查通过")

    print("初始交叉熵损失检查通过")







    
