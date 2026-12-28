# ========================================
# 模块一：导入已有模块
# ========================================

from pathlib import Path

from text_processing import read_text

from tokenizer_json import JsonTokenizer

# ========================================
# 模块二：设置文件路径
# ========================================

# 获取当前文件所在目录
folder = Path(__file__).resolve().parent

# 训练集路径
train_path = folder / "train.txt"

# 验证集路径
val_path = folder / "val.txt"

# 独立训练词表路径
vocab_path = folder / "train_vocab.json"

print("训练集路径:", train_path)

print("验证集路径:", val_path)

print("训练词表路径:", vocab_path)

# ========================================
# 模块三：读取训练集与验证集
# ========================================

# 读取训练集
train_documents = read_text(train_path).splitlines()

# 读取验证集
val_documents = read_text(val_path).splitlines()

print("\n========== 训练集 ==========")

for document in train_documents:
    print(document)

print("训练集文档数量:", len(train_documents))


print("\n========== 验证集 ==========")

for document in val_documents:
    print(document)

print("验证集文档数量:", len(val_documents))

# ========================================
# 模块四：准备训练文本
# ========================================

# 将训练集文档合并为字符串
train_text = "".join(train_documents)

# 检查训练文本是否为空
if not train_text:

    raise ValueError("训练集不能为空")

print("\n========== 训练文本 ==========")

print(train_text)

print("训练字符总数量:", len(train_text))

# ========================================
# 模块五：构建训练词表
# ========================================

# 创建分词器对象
tokenizer = JsonTokenizer()

# 只使用训练集构建词表
tokenizer.build_vocab(train_text)

print("\n========== 训练词表 ==========")

print("字符总数量:", tokenizer.total_chars)

print("词表大小:", tokenizer.vocab_size())

# 输出每个字符的信息
for char, info in tokenizer.vocab.items():

    print(
        char,
        "ID:", info["id"],
        "次数:", info["count"],
        "概率:", f'{info["probability"]:.2%}'
    )

# ========================================
# 模块六：保存独立训练词表
# ========================================

# 调用保存词表的方法
tokenizer.save_vocab(vocab_path)

print("\n========== 保存训练词表 ==========")

print("训练词表保存成功")

print("保存位置:", vocab_path)

print("词表大小:", tokenizer.vocab_size())

# ========================================
# 模块七（2.7）：重新加载并核对训练词表
# ========================================

# 创建新对象，确认仅靠 JSON 文件就能恢复词表
loaded_tokenizer = JsonTokenizer()
loaded_tokenizer.load_vocab(vocab_path)

# 正向词表记录每个字的编号、次数和概率，反向词表负责解码
if loaded_tokenizer.vocab != tokenizer.vocab:
    raise ValueError("保存前后的训练词表不一致")

if loaded_tokenizer.id_to_char != tokenizer.id_to_char:
    raise ValueError("保存前后的反向词表不一致")

print("\n========== 重新加载训练词表 ==========")
print("保存前后的正向词表和反向词表均一致")
print("词表大小:", loaded_tokenizer.vocab_size())
print("建表字符总数:", loaded_tokenizer.total_chars)


# ========================================
# 模块八（2.8）：使用同一份训练词表逐篇编码
# ========================================

def encode_documents(documents, tokenizer):
    # 每篇文档对应一个编号列表，保留文档边界
    encoded_documents = []

    for document in documents:
        token_ids = tokenizer.encode(document)
        encoded_documents.append(token_ids)

        print("原文:", document)
        print("编号:", token_ids)
        print("解码:", tokenizer.decode(token_ids))

    return encoded_documents


print("\n========== 训练集编码 ==========")
train_ids = encode_documents(train_documents, loaded_tokenizer)

print("\n========== 验证集编码 ==========")
val_ids = encode_documents(val_documents, loaded_tokenizer)


# ========================================
# 模块九（2.9）：统计验证集中的未知字符
# ========================================

# 从当前训练词表查询 <UNK> 的编号，词表变化时无需修改代码
unk_id = loaded_tokenizer.vocab["<UNK>"]["id"]

total_val_chars = 0
unknown_count = 0

for token_ids in val_ids:
    total_val_chars += len(token_ids)
    # 同一个未知字出现多次，每次都计入未知字符数量
    unknown_count += token_ids.count(unk_id)

print("\n========== 验证集未知字符统计 ==========")
print("<UNK> 编号:", unk_id)
print("验证集字符总数:", total_val_chars)
print("未知字符数量:", unknown_count)

# 空验证集没有可计算的比例，避免除以零
if total_val_chars > 0:
    unknown_ratio = unknown_count / total_val_chars
    print(f"未知字符比例: {unknown_ratio:.2%}")
else:
    print("验证集为空，无法计算未知字符比例")
