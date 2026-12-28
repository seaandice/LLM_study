# 创建model_config的字典

# 创建模型配置字典：
model_config={
    "model_name":"MiniGPT",# 模型名称m
    "num_layers":4,# 模型层数
    "hidden_size":128,# 隐藏层大小
    "num_heads":4,# 注意力头数
    "learning_rate":0.001# 学习率
}
#2.输出整个字典
print("模型配置字典:", model_config)
# 获取模型名称：
model_name=model_config["model_name"]
print("模型名称:", model_name)
# 获取隐藏层纬度：
hidden_size=model_config["hidden_size"]
print("隐藏层纬度:", hidden_size)
#5.修改模型层数：
model_config["num_layers"]=6
print("修改后的模型配置字典:", model_config)
#7.修改批量大小
model_config["batch_size"]=32
print("修改后的模型配置字典:", model_config)

#8.删除学习率：
del model_config["learning_rate"]
print("删除学习率后的模型配置字典:", model_config)

#9.读取字典中所有键值对：
for key, value in model_config.items():
    print(f"{key}: {value}")

#统计模型配置字典中键值对的数量：
config_length=len(model_config)
print("模型配置字典中键值对的数量:", config_length)

#任务2统计每个汉字出现的次数：
text="我喜欢学习人工智能，人工智能是未来的趋势。"
# 创建一个空字典来存储汉字出现的次数
char_count={}
# 遍历文本中的每个字符
for char in text:
    # 如果字符是汉字，则统计其出现次数
    if '\u4e00' <= char <= '\u9fff':
        if char in char_count:
            char_count[char] += 1
        else:
            char_count[char] = 1
# 输出每个汉字及其出现次数
for char, count in char_count.items():
    print(f"汉字: {char}, 出现次数: {count}")

#统计字符出现概率
total_chars=sum(char_count.values())
for char, count in char_count.items():
    probability=count/total_chars
    print(f"汉字: {char}, 出现次数: {count}, 出现概率: {probability:.2f}")

#自动构建词表，另外一词典保存出现次数
vocab={}
total_chars=sum(char_count.values())
for char, count in char_count.items():
    vocab[char]={
        "id":len(vocab),
        "count":count,
        "probability":count/total_chars
    }

# 任务 4.1～4.3：已知字符查词表，未知字符使用同一个特殊编号
vocab["<UNK>"] = {
    "id": len(vocab),
    "count": 0,
    "probability": 0.0
}
print("词表:", vocab)
print("查询“我”的编号:", vocab["我"]["id"])

input_text = "我喜欢学习人工智能"
token_ids = []

for char in input_text:
    if char in vocab:
        token_id = vocab[char]["id"]
        print(f"字符: {char}, 编号: {token_id}")
    else:
        token_id = vocab["<UNK>"]["id"]
        print(f"字符: {char} 不在词表中，使用未知词元编号: {token_id}")
    # 每读一个字符，只保存一次编号
    token_ids.append(token_id)

print("原始文本:", input_text)
print("原始序列长度:", len(input_text))
print("原始编码:", token_ids)
print("编码序列长度:", len(token_ids))

# 任务 4.4.1：从同一条编码序列构造输入和目标
X = token_ids[:-1]  # 最后一个位置没有下一个词元
Y = token_ids[1:]   # 第一个预测目标是原序列的第二个词元

print("输入序列:", X)
print("目标序列:", Y)
print("输入序列长度:", len(X))
print("目标序列长度:", len(Y))

if len(X) != len(Y):
    raise ValueError("输入序列和目标序列长度不相等")
print("输入序列和目标序列长度相等")

# 任务 4.4.2：检查每个位置的输入和下一个词元是否对齐
if len(token_ids) < 2:
    print("至少需要两个词元才能构成一个预测位置。")

for i in range(len(X)):
    print(f"第{i + 1}个位置：输入ID {X[i]}，目标ID {Y[i]}")

#遍历所有需要预测的位置
for i in range(len(X)):
    input_id = X[i]
    target_id = Y[i]
    print(f"位置 {i + 1}: 输入ID {input_id} -> 目标ID {target_id}") 
    #获取当前上下文
    context = input_text[:len(X)]
    print("当前上下文:", context)

#获取预测目标：
    target=input_text[1:len(Y)+1]
    print("预测目标:", target)

#输出结果
    print("输入序列:", X)
    print("目标序列:", Y) 


print("\n 模拟gpt上下文预测")

for i in range(len(X)):
    context = X[:i + 1]  # 当前上下文包括当前位置的输入
    target = Y[i]        # 当前预测目标是下一个词元
    print(f"输入：{context} -> 预测目标: {target}")

  
