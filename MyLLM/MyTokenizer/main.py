#读取文件：
from pathlib import Path
current_dir = Path(__file__).resolve().parent
data_path = current_dir / 'data.txt'

with open(data_path, 'r', encoding='utf-8') as file:
    text = file.read()
#用print()函数输出读取的文本内容
print("读取的文本内容:", text)
#用type()函数输出读取的文本内容的数据类型
print ("读取文本内容的数据类型是：",type(text))
#使用len()函数输出读取的文本内容的长度
print("读取文本内容的长度是：",len(text))

#文本清洗
#去掉首尾空白：
clean_text = text.strip()
#替换制定的字符：
clean_text = clean_text.replace("。","")

#处理换行符
clean_text = clean_text.replace("\n", "")

#输出清洗后的文字：
print("清洗后的文本内容:", clean_text)
#计算一共删除多少字符：
deleted_chars = len(text) - len(clean_text)
print("一共删除了多少字符:", deleted_chars)
#统计每个汉字出现的次数和频率
char_count = {}
for char in clean_text:
    if char in char_count:
        char_count[char] = char_count.get(char, 0) + 1
    else:
        char_count[char] = 1    
#统计数据规模：
#1.使用sum()函数计算总字符数
total_chars = sum(char_count.values())
#2.使用len()函数计算不同汉字的数量
unique_chars = len(char_count)
#3.使用set()函数计算不同汉字的数量
unique_chars_set = len(set(clean_text))
#判断统计总数是否等于清洗后的文本长度   
print("统计总数是否等于清洗后的文本长度:", total_chars == len(clean_text))


# ======================================
# 第三阶段：计算字符出现概率
# ======================================

char_probabilities = {}

for char, count in char_count.items():

    # 计算概率
    probability = count / total_chars

    # 保存概率
    char_probabilities[char] = probability

    # 输出统计结果
    print(f"字符: {char}, 出现次数: {count}, 出现概率: {probability:.2%}")

# 计算概率总和
total_probability = sum(char_probabilities.values())

print(f"概率总和: {total_probability:.2%}")


# ======================================
# 第四阶段：自动构建词表
# ======================================

# 4.1 创建正向词表
vocab = {}

for index, (char, count) in enumerate(char_count.items()):

    vocab[char] = {
        "id": index,
        "count": count,
        "probability": char_probabilities[char]
    }


# 4.2 添加未知词元
vocab["<UNK>"] = {
    "id": len(vocab),
    "count": 0,
    "probability": 0.0
}


# 4.3 构建反向词表
id_to_char = {}

for char, info in vocab.items():

    # 获取字符对应的编号
    token_id = info["id"]

    # 使用编号查询字符
    id_to_char[token_id] = char


# 4.4 输出完整词表
print("\n正向词表：")

for char, info in vocab.items():
    print(
        f"字符: {char}, "
        f"编号: {info['id']}, "
        f"次数: {info['count']}, "
        f"概率: {info['probability']:.2%}"
    )


# 4.5 验证词表
print("\n词表验证：")

print("正向词表大小:", len(vocab))
print("反向词表大小:", len(id_to_char))

print("我的编号:", vocab["我"]["id"])
print("学的编号:", vocab["学"]["id"])

print("未知词元编号:", vocab["<UNK>"]["id"])

print("编号0对应的字符:", id_to_char[0])
print("编号3对应的字符:", id_to_char[3])

print("两个词表长度是否一致:", len(vocab) == len(id_to_char))

#编写编码器函数：
def encode(text):
    token_ids = []

    for char in text:

        if char in vocab:
            token_id = vocab[char]["id"]
        else:
            token_id = vocab["<UNK>"]["id"]

        token_ids.append(token_id)

    return token_ids

# 编写解码器函数：
def decode(token_ids):
    chars = []

    for token_id in token_ids:

        if token_id in id_to_char:
            char = id_to_char[token_id]
        else:
            char = "<UNK>"

        chars.append(char)

    return "".join(chars)


