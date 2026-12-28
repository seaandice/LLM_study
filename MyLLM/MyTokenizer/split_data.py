# ========================================
# 模块一：导入模块与读取原始数据
# ========================================

from pathlib import Path

from text_processing import read_text, clean_text

# 获取当前文件所在目录
folder = Path(__file__).resolve().parent

# 获取数据文件路径
data_path = folder / "data.txt"

# 读取原始文本
original_text = read_text(data_path)

print("原始文本：")
print(original_text)

# ========================================
# 模块二：文本清洗与数据去重
# ========================================

# 保存清洗后的文档
documents = []

# 记录已经出现过的文档
seen = set()

# 按行读取文本
for line in original_text.splitlines():

    # 清洗文本
    document = clean_text(line)

    # 跳过空文本
    if not document:
        continue

    # 跳过重复文本
    if document in seen:
        continue

    # 记录已经出现的文本
    seen.add(document)

    # 保存有效文本
    documents.append(document)

print("\n清洗与去重后的数据：")

for document in documents:
    print(document)

print("文档总数：", len(documents))

# ========================================
# 模块三：设置数据集划分比例
# ========================================

# 验证集比例
val_ratio = 0.2

# 获取文档总数量
total_documents = len(documents)

# 检查文档数量
if total_documents < 2:
    raise ValueError("至少需要两份文档才能划分数据集")

# 计算验证集文档数量
val_size = max(1, int(total_documents * val_ratio))

print("\n文档总数量:", total_documents)

print("验证集比例:", val_ratio)

print("验证集数量:", val_size)

# ========================================
# 模块四：划分训练集与验证集
# ========================================

# 获取验证集
val_documents = documents[:val_size]

# 获取训练集
train_documents = documents[val_size:]

# ========================================
# 模块五：输出数据集划分结果
# ========================================

print("\n========== 训练集 ==========")

for document in train_documents:
    print(document)

print("训练集文档数量:", len(train_documents))


print("\n========== 验证集 ==========")

for document in val_documents:
    print(document)

print("验证集文档数量:", len(val_documents))

# ========================================
# 模块六：将列表转换成集合
# ========================================

# 将训练集转换成集合
train_set = set(train_documents)

# 将验证集转换成集合
val_set = set(val_documents)

print("\n========== 数据集集合 ==========")

print("训练集集合:", train_set)

print("验证集集合:", val_set)

# ========================================
# 模块七：计算数据集交集
# ========================================

# 查找重复文档
overlap = train_set & val_set

print("\n========== 数据重叠检查 ==========")

print("重复文档:", overlap)

print("重复文档数量:", len(overlap))

# ========================================
# 模块八：检查数据是否重叠
# ========================================

if overlap:

    raise ValueError(
        f"训练集与验证集存在重复文档: {overlap}"
    )

print("检查通过：训练集与验证集没有重复文档")

# ========================================
# 模块九：设置数据集保存路径
# ========================================

# 训练集保存路径
train_path = folder / "train.txt"

# 验证集保存路径
val_path = folder / "val.txt"

print("\n========== 数据集保存路径 ==========")

print("训练集保存路径:", train_path)

print("验证集保存路径:", val_path)

# ========================================
# 模块十：将列表转换成字符串
# ========================================

# 转换训练集
train_text = "\n".join(train_documents)

# 转换验证集
val_text = "\n".join(val_documents)

print("\n========== 训练集文本 ==========")

print(train_text)

print("\n========== 验证集文本 ==========")

print(val_text)
# ========================================
# 模块十一：保存训练集与验证集
# ========================================

# 保存训练集
train_path.write_text(
    train_text,
    encoding="utf-8"
)

# 保存验证集
val_path.write_text(
    val_text,
    encoding="utf-8"
)

print("\n========== 保存结果 ==========")

print("训练集保存成功")

print("验证集保存成功")
# ========================================
# 模块十二：重新读取并检查保存结果
# ========================================

# 重新读取训练集
loaded_train = read_text(train_path).splitlines()

# 重新读取验证集
loaded_val = read_text(val_path).splitlines()

# 检查训练集是否一致
if loaded_train != train_documents:
    raise ValueError("训练集保存前后不一致")

# 检查验证集是否一致
if loaded_val != val_documents:
    raise ValueError("验证集保存前后不一致")

print("\n========== 数据完整性检查 ==========")

print("训练集保存前后一致")

print("验证集保存前后一致")

print("训练集文档数量:", len(loaded_train))

print("验证集文档数量:", len(loaded_val))










