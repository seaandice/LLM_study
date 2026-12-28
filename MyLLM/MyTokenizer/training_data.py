# ========================================
# 任务9.1：导入需要的模块
# ========================================

from pathlib import Path

import torch

from pipeline import load_or_build

from text_processing import read_text, clean_text

# 获取当前文件所在目录
folder = Path(__file__).resolve().parent

# 设置训练文本路径
data_path = folder / "data.txt"

# 设置词表路径
vocab_path = folder / "vocab.json"
# 加载已有分词器
tokenizer, status = load_or_build(
    data_path,
    vocab_path
)

print("运行状态:", status)

print("词表大小:", tokenizer.vocab_size())

# ========================================
# 任务9.2：读取与清洗训练文本
# ========================================

original_text = read_text(data_path)

print("原始训练文本:")

print(original_text)

# 创建空列表保存清洗后的句子
sentences = []

# 按行读取并清洗
for line in original_text.splitlines():

    sentence = clean_text(line)

    if sentence:
        sentences.append(sentence)

print("清洗后的句子:", sentences)

print("句子数量:", len(sentences))

text = "我喜欢学习\n人工智能"

print(text.splitlines())

# ========================================
# 任务9.3：将文字转换为 Token ID
# ========================================

encoded_sentences = []

for sentence in sentences:

    token_ids = tokenizer.encode(sentence)

    encoded_sentences.append(token_ids)

    print("原始文字:", sentence)

    print("编码结果:", token_ids)

    print("Token数量:", len(token_ids))

    print("-" * 30)

# ========================================
# 任务9.4：将列表转换为张量
# ========================================

first_ids = encoded_sentences[0]

print("原始列表:", first_ids)

print("原始类型:", type(first_ids))


tokens = torch.tensor(
    first_ids,
    dtype=torch.long
)

print("Token张量:", tokens)

print("张量形状:", tokens.shape)

print("张量维度:", tokens.ndim)

print("数据类型:", tokens.dtype)

print("元素数量:", tokens.numel())

print("计算设备:", tokens.device)

# ========================================
# 任务9.5：构建输入X和目标Y
# ========================================

X = tokens[:-1]

print("模型输入X:", X)

Y = tokens[1:]

print("训练目标Y:", Y)

print("X的形状:", X.shape)

print("Y的形状:", Y.shape)

assert X.shape == Y.shape, "输入与目标形状不一致"

# ========================================
# 任务9.6：使用滑动窗口构建训练样本
# ========================================

# 1. 设置模型输入序列长度
block_size = 8

# 2. 设置原始窗口长度
# 多出的一个Token用于构建预测目标
window_size = block_size + 1

# 3. 设置滑动步长
stride = 1

# 4. 创建空列表，保存所有训练样本
windows = []

# 5. 遍历每一条已经编码的句子
for ids in encoded_sentences:

    # 6. 计算当前句子的Token数量
    sequence_length = len(ids)

    # 7. 跳过长度不足的句子
    if sequence_length < window_size:
        continue

    # 8. 使用滑动窗口截取训练样本
    for start in range(0, sequence_length - window_size + 1, stride):

        # 9. 计算窗口结束位置
        end = start + window_size

        # 10. 截取当前窗口
        window = ids[start:end]

        # 11. 保存当前训练样本
        windows.append(window)


# ========================================
# 检查训练数据
# ========================================

if not windows:
    raise ValueError("没有足够长的文本构建训练样本")

# 检查每条训练样本的长度
for window in windows:

    assert len(window) == window_size, "训练样本长度错误"


# ========================================
# 输出训练数据信息
# ========================================

print("\n========== 滑动窗口构建结果 ==========")

print("输入序列长度:", block_size)

print("原始窗口长度:", window_size)

print("滑动步长:", stride)

print("训练样本数量:", len(windows))


# ========================================
# 输出全部训练样本并解码验证
# ========================================

for index, window in enumerate(windows):

    # 将Token ID还原为文字
    decoded_text = tokenizer.decode(window)

    print(f"\n第 {index + 1} 条训练样本")

    print("Token ID:", window)

    print("对应文字:", decoded_text)

    print("样本长度:", len(window))

    print("-" * 40)

# ========================================
# 任务9.7：构建批量训练张量
# ========================================

if not windows:
    raise ValueError("没有足够长的文本构建训练样本")

all_tokens = torch.tensor(
    windows,
    dtype=torch.long
)

print("训练数据形状:", all_tokens.shape)

print("训练数据维度:", all_tokens.ndim)

print("训练数据元素数量:", all_tokens.numel())

X_batch = all_tokens[:, :-1]

print("输入张量形状:", X_batch.shape)

print("前两条输入样本:")

print(X_batch[:2])

Y_batch = all_tokens[:, 1:]

print("目标张量形状:", Y_batch.shape)

print("前两条目标样本:")

print(Y_batch[:2])


# ========================================
# 任务9.8：自动化检查
# ========================================

assert X_batch.shape == Y_batch.shape, \
    "输入和目标形状不一致"

assert X_batch.ndim == 2, \
    "输入必须是二维张量"

assert X_batch.shape[1] == block_size, \
    "输入序列长度错误"

print("形状检查通过")

assert X_batch.dtype == torch.long, \
    "输入数据类型错误"

assert Y_batch.dtype == torch.long, \
    "目标数据类型错误"

print("数据类型检查通过")

assert all_tokens.min().item() >= 0, \
    "出现负数Token编号"

assert all_tokens.max().item() < tokenizer.vocab_size(), \
    "Token编号超出词表范围"

print("Token编号检查通过")

assert torch.equal(
    X_batch[:, 1:],
    Y_batch[:, :-1]
), "输入与目标的错位关系错误"

print("输入与目标错位检查通过")

# 提取第一条样本

input_ids = X_batch[0].tolist()

target_ids = Y_batch[0].tolist()

input_text = tokenizer.decode(input_ids)

target_text = tokenizer.decode(target_ids)

print("模型输入:", input_text)

print("训练目标:", target_text)

print("========== 训练数据验证 ==========")

for i in range(len(input_ids)):

    context_ids = input_ids[:i + 1]

    answer_id = target_ids[i]

    context = tokenizer.decode(context_ids)

    answer = tokenizer.decode([answer_id])

    print(f"{context} → {answer}")