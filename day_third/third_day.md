# 第三天学习笔记 · 用五句话训练一个能续写的 Bigram 语言模型

[第一天笔记](../day_first/first_day.md) · [第二天笔记](../day_second/second_day.md) · [11 天打卡页](../MiniGPT-NVIDIA-15天学习打卡.html) · [项目源码](../MyLLM/MyTokenizer/) · [本次实验结果](./day3_results.json)

> **今天的主线**　输入“我”，模型为什么会接“希”？先看训练材料给了它哪些例子，再跟踪一次参数更新，最后从保存的权重中找出决定这个字的两个分数。

| 复习入口 | 已经完成的实验 | 实际结果 |
|---|---|---|
| [任务 1–2 · 分文档与建词表](#1-划分文档与建立词表) | 先划分，再用训练集建表 | 4 份训练文档、1 份验证文档、35 个词元 |
| [任务 3–5 · 从窗口到一批数据](#2-从五个字到一批训练数据) | 每篇单独切窗，按批读取，解码核对 | 30 个训练窗口、5 个验证窗口 |
| [任务 6–7 · 预测下一个字](#3-bigram-怎样预测下一个字) | 用一张可学习的表给下一个字打分 | 35 × 35，共 1225 个参数 |
| [任务 8 · 训练与验证](#4-从一次更新到一百次更新) | 同一批数据记录首尾，再独立验证 | 第一批损失从 3.555348 降到 2.124639 |
| [任务 9 · 文字生成](#6-从分数到一段文字) | 以“我”开头，每种方法续写 12 个词元 | 贪心与随机采样各一段 |
| [任务 10 · 保存与重载](#7-模型权重与重新加载) | 重建模型，恢复权重，比较同一输入的原始分数 | 105 个分数逐项相同，最大绝对差为 0 |

[三种损失](#5-读懂三种损失) · [JSON 逐行索引](#8-读懂-day3_resultsjson) · [终端与报错](#9-终端操作与排错速查) · [十分钟复习](#10-十分钟复习路线)

## 1. 划分文档与建立词表

[原始语料](../MyLLM/MyTokenizer/data.txt) · [划分脚本](../MyLLM/MyTokenizer/split_data.py) · [建表脚本](../MyLLM/MyTokenizer/build_train_vocab.py) · [训练集](../MyLLM/MyTokenizer/train.txt) · [验证集](../MyLLM/MyTokenizer/val.txt)

**问题**　用学过的句子考模型，损失降低可以说明它更适应这些句子。还需要留出一些没有直接用于更新参数的文字，检查换了原文之后的表现。

**做法**　每行看作一份文档。去掉首尾空白和中文句号，忽略空行，按清洗后的内容去重。本次按原顺序保留第一行做验证，其余四行训练。验证集占 1/5。

| 用途 | 清洗后的文字 | 字数 | 长度为 5 的窗口数 |
|---|---|---:|---:|
| 训练 | 我喜欢学习深度学习 | 9 | 5 |
| 训练 | 人工智能正在改变世界 | 10 | 6 |
| 训练 | 深度学习是人工智能的一部分 | 13 | 9 |
| 训练 | 我希望能够独立构建大语言模型 | 14 | 10 |
| 验证 | 我喜欢学习人工智能 | 9 | 5 |

四份训练文档共 46 个字符。**两边没有完全相同的文档，但都出现了“我喜欢学习”这个五字窗口。** 这五句话足够检查程序是否工作，凭这组验证损失还不能判断模型能否写好陌生句子。

```mermaid
flowchart TD
    A["按行清洗、去重后的 5 份文档"] --> B["4 份训练文档"]
    A --> C["1 份验证文档"]
    B --> D["只用训练文字建立词表"]
    B --> E["分别编码训练文档"]
    C --> F["编码验证文档"]
    D --> E
    D --> F
    E --> G["每篇单独切窗，共 30 个"]
    F --> H["单独切窗，共 5 个"]
    style D fill:#fef3c7,color:#111
    style G fill:#dcfce7,color:#111
    style H fill:#dbeafe,color:#111
```

### 同一个字必须一直用同一个编号

建表时，`"".join(train_documents)` 便于统计所有训练字符。切窗口时，仍要保留原来的四份文档，避免把上一句的“习”和下一句的“人”误当成训练样本。

训练词表有 34 个不同的汉字，加上一个 `<UNK>`，共 35 项。验证集中没有未知字符。词表的作用是确定“哪个编号代表哪个字”，字符的出现次数还能用来计算字频。

| 文件 | 用途 | “人”的编号 | “深”的编号 |
|---|---|---:|---:|
| [vocab.json](../MyLLM/MyTokenizer/vocab.json) | 第二天保留的旧词表 | 5 | 9 |
| [train_vocab.json](../MyLLM/MyTokenizer/train_vocab.json) | 第三天只用训练文档建立的词表 | 7 | 5 |
| [outputs/bigram/vocab.json](./bigram_vocab.json) | 随模型保存的训练词表副本 | 7 | 5 |

即使两张表都有 35 项，也可能把同一行权重解释成不同的字。加载时要对照整张 `id_to_char`，单看长度会漏掉这个问题。

## 2. 从五个字到一批训练数据

[Dataset](../MyLLM/MyTokenizer/dataset.py) · [DataLoader](../MyLLM/MyTokenizer/dataloader.py) · [保存的批次样例](./batch_example.json)

**问题**　原文只有文字，没有单独标好的答案。用每个位置后面的真实字符，就能从一段原文中构造多道预测题。

### 2.1 先手工拆一个窗口

从第一篇训练文档取“我喜欢学习”。用 4 个输入位置，需要多取第 5 个字给最后一个位置当答案。

```python
window = [0, 1, 2, 3, 4]      # 我 喜 欢 学 习
x = window[:-1]
y = window[1:]
print(x, y)
# [0, 1, 2, 3] [1, 2, 3, 4]
```

| 位置 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 输入 X | 我 | 喜 | 欢 | 学 |
| 目标 Y | 喜 | 欢 | 学 | 习 |
| 一次预测 | 我 → 喜 | 喜 → 欢 | 欢 → 学 | 学 → 习 |

`X` 和 `Y` 的长度都要等于 4。还要核对它们是否恰好错开一位。如果不切掉 `Y` 的第一个字，第 0 个位置就会被要求用“我”预测“我”。

### 2.2 再把窗口右移一位

| 起点 | 五字窗口 | X | Y |
|---:|---|---|---|
| 0 | 我喜欢学习 | 我喜欢学 | 喜欢学习 |
| 1 | 喜欢学习深 | 喜欢学习 | 欢学习深 |
| 2 | 欢学习深度 | 欢学习深 | 学习深度 |
| 3 | 学习深度学 | 学习深度 | 习深度学 |
| 4 | 习深度学习 | 习深度学 | 深度学习 |

步长为 1 时，文档长度为 `N`，输入长度为 `T`，可用窗口数为 `max(0, N - T)`。本次 `9 - 4 = 5`。“我”已经在第一个窗口中参与训练，移动窗口是为了让新的位置进入固定长度的样本。

### 2.3 Dataset 负责取一条，DataLoader 负责组一批

`LanguageModelDataset.__len__()` 返回总窗口数。`__getitem__(index)` 取出一个窗口并构造两个 `torch.long` 类型的编号张量。`DataLoader` 把多条样本叠在一起。

下面这段可以在 `MyTokenizer` 目录里单独运行。

```python
from dataloader import create_dataloaders

tok, train_loader, val_loader = create_dataloaders(
    block_size=4, batch_size=3, shuffle_train=False
)
x, y = next(iter(train_loader))
print(x.shape, y.shape)
print(tok.decode(x[0].tolist()), "→", tok.decode(y[0].tolist()))
print(len(train_loader.dataset), len(train_loader))
# torch.Size([3, 4]) torch.Size([3, 4])
# 我喜欢学 → 喜欢学习
# 30 10
```

| 数据 | 窗口数 | 每轮批数 | 最后一批样本数 | 每轮预测位置 |
|---|---:|---:|---:|---:|
| 训练集 | 30 | 10 | 3 | 120 |
| 验证集 | 5 | 2 | 2 | 20 |

**两次看到的第一行不同是有原因的。** `dataloader.py` 默认打乱训练样本，保存的批次样例以“人工智能 → 工智能的”开头。`train_loop.py` 为了让前后对比方便，显式设了 `shuffle_train=False`，第一行是“我喜欢学 → 喜欢学习”。验证集始终按顺序读取。

## 3. Bigram 怎样预测下一个字

[模型源码与形状检查](../MyLLM/MyTokenizer/bigram.py)

### 3.1 从手算条件概率开始

三句话“我喜欢学习”“我喜欢编程”“我热爱生活”里，“我”后面有两次接“喜”，一次接“热”。因此这三句中“看见我，再看见喜”的经验条件概率是

$$
P(\text{喜}\mid\text{我})=\frac{\text{我喜出现次数}}{\text{我后面还有字的次数}}=\frac{2}{3}.
$$

换成项目实际的训练文档，“我→喜”和“我→希”各出现一次，按计数计算各占一半。这和词表中“喜”占全部字符的比例是两个问题。模型又有自己的预测概率，它从全零权重开始、经过有限次更新，结果不必等于计数比例。

### 3.2 一行权重就是当前字的 35 个候选分数

```python
from torch import nn

table = nn.Embedding(35, 35)
nn.init.zeros_(table.weight)
logits = table(x)       # x 来自上一节
print(table.weight.shape, logits.shape)
# torch.Size([35, 35]) torch.Size([3, 4, 35])
```

第一维对应当前字的编号，第二维对应候选下一个字的编号。例如 `W[0, 1]` 是“我 → 喜”的分数。这里的模型只有这一张表，读取输入编号对应的行，就是前向传播。

| 表达式 | 形状 | 如何读 |
|---|---|---|
| `x`、`y` | `[3, 4]` | 3 条序列，每条 4 个位置 |
| `logits` | `[3, 4, 35]` | 每个位置都有 35 个候选分数 |
| `logits[0, 0]` | `[35]` | 第一条样本中“我”对应的一整行 |
| `logits[0, 0, 1]` | `[]` | 第一处“我 → 喜”的一个分数 |
| `logits.reshape(-1, 35)` | `[12, 35]` | 合并批次和位置，保留每题的 35 个选项 |
| `y.reshape(-1)` | `[12]` | 12 道题各自的答案编号 |

**输入长度 4 与模型记忆长度是两回事。** 这个模型一次并行处理 4 个位置，每个位置只查当前字对应的一行。给它“我喜欢”和“大家喜欢”，最后一个字同为“欢”，两次最后位置的预测分数完全相同。

### 3.3 从分数到概率，再到损失

```python
import torch
import torch.nn.functional as F

probs = torch.softmax(logits, dim=-1)
target_id = y[0, 0].item()
first_loss = -torch.log(probs[0, 0, target_id])
loss = F.cross_entropy(logits.reshape(-1, 35), y.reshape(-1))
print(f"{probs[0, 0, target_id].item():.4%}")
print(f"{first_loss.item():.6f}", f"{loss.item():.6f}")
# 2.8571%
# 3.555348 3.555348
```

`dim=-1` 表示沿 35 个候选字计算概率。每个位置的概率之和都应该接近 1。手工计算用正确答案的概率，调用 `F.cross_entropy` 时直接给原始分数和正确编号，避免重复使用 Softmax。

$$
L_i=-\ln p_i(\text{正确字}),\qquad L=\frac{1}{12}\sum_{i=1}^{12}L_i.
$$

初始权重全是 0，所以每道题的正确答案概率都是 `1/35`，初始损失是 `ln(35) ≈ 3.555348`。这解释了第一次手算和整批平均值为什么相同。训练后，各位置的正确答案概率会分开。

## 4. 从一次更新到一百次更新

[单步实验](../MyLLM/MyTokenizer/train_bigram.py) · [完整训练、交互与保存](../MyLLM/MyTokenizer/train_loop.py)

**问题**　前向传播能给出分数，计算损失能评价分数。要让下一次的预测发生变化，还需要修改那张权重表。

```mermaid
flowchart TD
    A["读取当前批次 X 和 Y"] --> B["清掉上一步梯度"]
    B --> C["前向传播，按 X 查表"]
    C --> D["用 Y 计算平均交叉熵"]
    D --> E["backward 计算每个参数的梯度"]
    E --> F["step 按梯度更新同一张表"]
    F --> G{"完成 10 轮？"}
    G -->|继续| A
    G -->|完成| H["共更新 100 步"]
    style D fill:#fef3c7,color:#111
    style F fill:#dcfce7,color:#111
```

### 4.1 拆开一次更新

第 2 至 6 节的 Python 代码可以在同一进程内顺序运行。下面用项目里的类重新建一张全零表，沿用已读取的训练批次。这样可以独立复做训练，不会写入模型文件。

```python
from bigram import BigramLanguageModel

vocab_size = tok.vocab_size()
model = BigramLanguageModel(vocab_size)
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

def batch_loss(logits, targets):
    return F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
```

模型和优化器在循环外创建一次，所有批次共用。下面的函数每调用一次，就完成一次参数更新。

```python
def train_one_batch(batch_x, batch_y):
    optimizer.zero_grad()                 # 清除旧梯度，保留权重
    logits = model(batch_x)               # 使用当前权重打分
    loss = batch_loss(logits, batch_y)    # 计算当前批次的平均损失
    loss.backward()                       # 把梯度写到参数的 .grad
    optimizer.step()                      # SGD 真正更新参数
```

用第一天学过的更新式，跟踪“我 → 喜”这一个参数。第一批有 12 个位置，其中只有一个输入是“我”，它的正确答案正好是“喜”。交叉熵对正确候选分数的梯度为预测概率减 1，整批取平均还要除以 12。

$$
g=\frac{1/35-1}{12}\approx-0.080952,\qquad
w_{\mathrm{new}}=0-0.5\times(-0.080952)\approx0.040476.
$$

梯度为负，减去这个负数就提高了“喜”的分数。第一批只有“我、喜、欢、学、习、深”这 6 种输入，所以这一步共改变了 6 行、210 个参数。更新后需要再运行一次 `model(x)`，原先计算好的 `logits` 仍然保存更新前的数值。

### 4.2 两层循环各管一件事

```python
epochs = 10
step = 0
model.train()
for epoch in range(1, epochs + 1):
    for batch_x, batch_y in train_loader:
        train_one_batch(batch_x, batch_y)
        step += 1
print(step)
# 100
```

- **Batch** 是一次取到的数据，本次每批 3 条窗口、共 12 个预测位置。
- **Step** 是一次参数更新。本实验每批调用一次 `optimizer.step()`。
- **Epoch** 是完整遍历一次训练集。每轮 10 批，10 轮共更新 100 次，累计处理 1200 个预测位置。相邻窗口有重叠，许多位置会重复出现。

### 4.3 追踪同一批数据

训练时换批次，检查时固定第一批。这样同一道题的变化可以直接比较。下表保留关键节点，第一列是已经完成的更新次数。

| 步数 | 第一批平均损失 | “我 → 喜”的概率 |
|---:|---:|---:|
| 0 | 3.555348 | 2.8571% |
| 1 | 3.461054 | 2.9751% |
| 10 | 3.388758 | 2.9713% |
| 20 | 3.225239 | 3.0895% |
| 50 | 2.761117 | 3.4687% |
| 80 | 2.482720 | 3.7429% |
| 100 | 2.124639 | 4.1881% |

```mermaid
xychart-beta
    title "固定第一批的平均交叉熵"
    x-axis "已更新步数" [0,10,20,30,40,50,60,70,80,90,100]
    y-axis "平均损失" 2 --> 3.7
    line [3.555348,3.388758,3.225239,3.065540,2.910522,2.761117,2.618245,2.482720,2.355134,2.235780,2.124639]
```

**第 1 步到第 10 步发生了什么？** 第 1 批出现“我喜欢”，提高了“喜”的分数。第 7 批出现“我希望”，同一行里“希”也要得到更高的分数。“我 → 喜”的概率从 2.9751% 回落到 2.9713%，而第一批 12 个位置的平均损失继续下降。一个候选字的概率与整批平均损失可以同时下降。

## 5. 读懂三种损失

**问题**　日志里看到的 `2.124639` 和文件里的 `2.223334` 分别衡量哪些数据？

| 数值 | 用第 100 步的同一个模型评估 | 来源 |
|---:|---|---|
| 2.124639 | 固定的第一批，共 12 个位置 | `show_result(100)` |
| 2.083409 | 整个训练集，共 120 个位置 | 本次检查时冻结最终参数，重新遍历训练集复算 |
| 2.223334 | 整个验证集，共 20 个位置 | `model.pt` 和 `day3_results.json` 中的验证损失 |

第二行是用相同最终权重评估所有训练样本。训练过程中每批开始时的权重都在变，逐步记录的训练损失平均值会有不同的含义。

验证时调用 `model.eval()` 切换到评估模式，再用 `torch.no_grad()` 关闭梯度记录。两者分工不同，本模型在验证时也没有调用 `optimizer.step()`。

```python
total_loss = 0.0
total_tokens = 0
model.eval()
with torch.no_grad():
    for val_x, val_y in val_loader:
        loss = batch_loss(model(val_x), val_y)
        count = val_y.numel()
        total_loss += loss.item() * count
        total_tokens += count

val_loss = total_loss / total_tokens
print(total_tokens, f"{val_loss:.6f}")
# 20 2.223334
```

第 1 批有 3 条样本，第 2 批只有 2 条。要让每个位置的权重相同，先把两个平均损失乘回各自的位置数。

$$
L_{\mathrm{val}}=\frac{12\times 2.355195+8\times 2.025543}{12+8}\approx2.223334.
$$

这一做法要求验证集至少有一个可用窗口。本次有 5 个。若换成很短的语料，先检查 `len(val_loader.dataset)`，防止分母为零。

## 6. 从分数到一段文字

**问题**　模型一次只为下一个字打分，怎样得到一段连续的文字？

**做法**　选择一个编号，追加到列表末尾，再用新的末字继续预测。`generate("我", 12)` 会保留开头，加上 12 个新词元。

```mermaid
flowchart TD
    A["开头 我，编号列表为 0"] --> B["按最后一个编号查表"]
    B --> C["35 个候选分数"]
    C --> D["贪心选择 argmax"]
    C --> E["Softmax 后按概率抽样"]
    D --> F["追加新编号"]
    E --> F
    F --> G{"已追加 12 次？"}
    G -->|继续| B
    G -->|完成| H["decode 还原文字"]
```

### 6.1 从已保存的参数里读出答案

使用上面训练完的模型和词表，或者使用加载脚本恢复的那一对模型和词表。下面用同一行权重对照“希”和“喜”。

```python
tokenizer = tok  # 如果在加载脚本中运行，已有 tokenizer，可跳过本行
row = model.embedding.weight[tokenizer.encode("我")[0]]
probs = row.softmax(dim=-1)
for char in ["希", "喜", "欢"]:
    j = tokenizer.encode(char)[0]
    print(char, j, f"{row[j].item():.6f}", f"{probs[j].item():.4%}")
# 希 22 0.388180 4.1906%
# 喜 1 0.387582 4.1881%
# 欢 2 -0.023508 2.7764%
```

“希”的原始分数只比“喜”高约 0.000598。贪心选择只看排名，所以第一个生成的字是“希”。接着查第 22 行得到“望”，再查“望”对应的行得到“能”。**最高概率只有约 4.19%，排在第一位不代表模型很有把握。**

### 6.2 两种选择方式

| 方式 | 代码 | 本次实验的实际输出 |
|---|---|---|
| 贪心选择 | `torch.argmax(scores).item()` | 我希望能够独立构建大语言模 |
| 随机采样 | `torch.multinomial(probs, 1).item()` | 我够独深够我构喜变是人语大 |

Softmax 保持候选顺序，所以贪心选择可以直接对原始分数取最大值。随机采样时，35 个选项中许多仍有相近的概率，抽出的字容易连不成句。这里使用 `torch.manual_seed(42)`，便于在本次 CPU 环境复现实验。

训练脚本支持连续输入。`prompt[:-1]` 保留前缀，`prompt[-1]` 取最后一个字。空输入要先跳过，否则取末字会越界。输入“退出”离开循环后，当前版本的训练脚本才会验证并保存模型。

```text
你输入 > 我喜欢
贪心续写 > 我喜欢学习是人工智能够独立构建
```

观察“人工智能够”这一段。“智能”的“能”与“能够”的“能”使用同一行参数。模型只知道眼前的字是“能”，可能把不同句子中学到的相邻字符接起来。这个例子直接展示了 Bigram 的局限。

## 7. 模型权重与重新加载

[模型定义](../MyLLM/MyTokenizer/bigram.py) · [训练与保存](../MyLLM/MyTokenizer/train_loop.py) · 模型文件 `outputs/bigram/model.pt`（在本地训练后生成） · [加载与导出](../MyLLM/MyTokenizer/load_bigram.py)

**问题**　程序关闭后，内存里的权重会消失。只重新创建 `BigramLanguageModel(35)`，得到的又是一张全零表。怎样把训练结束时的预测恢复出来？

**做法**　保存权重和匹配的词表。重新启动时按原结构创建模型，装回参数，再用相同文字核对每一个原始分数。

| 部分 | 本项目中的文件或变量 | 解决的问题 |
|---|---|---|
| 模型结构 | `bigram.py` | 说明如何按编号查表 |
| 模型权重 | `data["weights"]["embedding.weight"]` | 保存 35 × 35 个学出来的浮点数 |
| 分词器和词表 | `tokenizer_json.py` 与模型目录的 `vocab.json` | 把字和编号互相转换 |
| 模型检查点 | `model.pt` | 把权重、编号映射、测试文字、参考分数与验证损失存到硬盘 |
| 推理程序 | `load_bigram.py` | 加载已有参数，计算分数，生成并导出两段文字 |
| 实验记录 | `day3_results.json` | 保留可直接阅读和比较的实验结果 |

`float32` 每个数字占 4 字节，所以纯参数占 `1225 × 4 = 4900` 字节。本次 `model.pt` 大小为 7701 字节，额外部分包括测试张量、其他字段和序列化信息。当前检查点足够恢复推理，没有记录优化器状态和训练步数。

**本地部署的直观含义**　把结构代码、权重、词表、Python 环境和输入输出程序放在一起，让使用者可以获得预测。本次已经能在 Mac 上直接重载做推理。交互入口在 `train_loop.py`，固定案例的重载与导出入口在 `load_bigram.py`。

### 7.1 保存端与加载端的对应关系

```mermaid
flowchart TD
    A["训练完成的模型"] --> B["state_dict 提取参数"]
    B --> C["torch.save 写入 model.pt"]
    A --> D["save_vocab 写入 vocab.json"]
    C --> E["torch.load 读回字典"]
    D --> F["load_vocab 恢复编号表"]
    E --> G["检查每个编号对应的字"]
    F --> G
    G --> H["创建同结构模型，load_state_dict 装入权重"]
    H --> I["重新输入 我喜欢"]
    I --> J["逐个对照 105 个分数"]
    J --> K["生成两段续写，导出 JSON"]
```

`model.state_dict()` 取出模型状态，`torch.save(...)` 把它和检查数据写入文件。反过来，`torch.load(...)` 读回整个字典，`model.load_state_dict(data["weights"])` 将权重填进模型。仅仅读文件，还没有把新建模型的零值替换掉。

### 7.2 load_bigram.py 逐行复习索引

| 行号 | 代码在做什么 | 核对依据 |
|---|---|---|
| 1–8 | 导入 JSON、路径工具、PyTorch、模型和分词器 | 不导入会自动开始训练的 `train_loop.py` |
| 10–14 | 用 `__file__` 定位模型目录并恢复词表 | 从不同工作目录启动，仍读取同一个目录 |
| 16–20 | 读取 `model.pt`，映射到 CPU | 使用 `weights_only=True`，读回保存的字典 |
| 23–24 | 对照编号与字符的完整映射 | 编号有错就停止，避免错用旧词表 |
| 27–35 | 创建结构、恢复参数、切换评估模式 | 权重形状为 `[35, 35]` |
| 38–46 | 把“我喜欢”编码成 `[[0, 1, 2]]` 并预测 | 输出为 `[1, 3, 35]` |
| 49–54 | `torch.equal` 逐项比较，显示保存时的验证损失 | 105 项完全相等。这里读取的是存档数值 |
| 58–66 | `next_token` 根据末字选择下一个编号 | 只取最后一行，等价于在完整序列的输出中取最后位置 |
| 70–80 | `generate` 检查空输入、循环追加、解码 | 已有开头保留，每次多一个词元 |
| 84–95 | 固定随机种子，构造七个字段的结果字典 | 两段续写从“我”开始，分数对照用“我喜欢” |
| 98–102 | 用 `.tolist()` 后得到的列表写入 UTF-8 JSON | `ensure_ascii=False` 保留中文，`allow_nan=False` 阻止写入无效数值 |
| 104–106 | 显示两段文字与结果路径 | 便于在终端核对 |

`if __name__ == "__main__"` 控制导出部分。直接运行脚本会生成结果文件，重复运行会更新同一路径。脚本开头的模型加载与分数检查仍然在顶层执行。

## 8. 读懂 day3_results.json

[打开完整实验结果](./day3_results.json)

**为什么要比较原始分数？** 如果两次的最高分都属于“希”，即便其他 34 个分数发生变化，贪心输出仍可能相同。检查同一个输入的全部分数能发现这种差异。

| JSON 行号 | 字段 | 本次核对结果 |
|---|---|---|
| 2 | 开头 | “我” |
| 3 | 贪心续写 | 我希望能够独立构建大语言模 |
| 4 | 随机续写 | 我够独深够我构喜变是人语大 |
| 5 | 测试文字 | “我喜欢”，共 3 个预测位置 |
| 6–120 | 重载前分数 | 来自检查点。形状 `[1, 3, 35]`，105 个有限数值 |
| 121–235 | 重载后分数 | 重新计算，形状相同，105 项逐项一致 |
| 236 | 验证损失 | `2.223334217071533`，另用验证集复算到小数点后六位一致 |

### 8.1 只读复核，不改已有文件

在 `MyTokenizer` 目录中，下面两个 Python 代码块可以依次运行。先用第一个块把 JSON 读回字典。

```python
from pathlib import Path
import json
import torch

path = Path("outputs/bigram/day3_results.json")
report = json.loads(path.read_text(encoding="utf-8"))
print(len(report), report["开头"], report["测试文字"])
# 7 我 我喜欢
```

第二个块检查数组形状、最大差值和具体位置。`before[0, 0, 22]` 读的是第一条样本、第一个字“我”对应候选字“希”的原始分数。

```python
before = torch.tensor(report["重载前分数"])
after = torch.tensor(report["重载后分数"])
print(before.shape, after.shape)
print(before.numel(), torch.equal(before, after))
print((before - after).abs().max().item())
print(f"{before[0, 0, 22].item():.6f}")
# torch.Size([1, 3, 35]) torch.Size([1, 3, 35])
# 105 True
# 0.0
# 0.388180
```

只比较两组数组，能确认文件内部的一致性。本次还用模型中的实际权重按输入编号提取了第 0、1、2 行，核对两组分数，并单独遍历了 20 个验证位置。临时目录中从头训练得到的 1225 个参数也与项目里的原权重完全相同。

## 9. 终端操作与排错速查

先进入项目目录。下面的命令直接指定已有虚拟环境的解释器。

```bash
cd "$HOME/Documents/LLM_study/MyLLM/MyTokenizer"
```

### 只重载、生成和导出

```bash
../.venv/bin/python load_bigram.py
```

```text
重载检查通过，原始分数完全一致
保存时的验证损失 2.223334
贪心续写 > 我希望能够独立构建大语言模
随机续写 > 我够独深够我构喜变是人语大
```

最后一行会显示 `outputs/bigram/day3_results.json` 的完整路径。该命令更新实验报告，保留原有权重和词表。

### 重新训练并进入终端交互

```bash
../.venv/bin/python train_loop.py
```

该命令会从全零参数开始训练。输入“退出”后，脚本才会在原目录写入本次模型和词表。如果只是想检查已保存的模型，用上一条加载命令即可。

### 常见现象

| 现象 | 原因与处理 |
|---|---|
| `can't open file .../LLM_study/load_bigram.py` | Python 还没找到脚本。用 `pwd` 确认目录，再进入 `MyLLM/MyTokenizer` |
| `FileNotFoundError .../outputs/bigram/vocab.json` | 脚本已启动，模型目录缺词表。检查 `tokenizer.save_vocab(...)` 是否执行，避免直接拿项目根目录的旧词表替换 |
| `NameError: flat_logits` | 先定义 `flat_logits = logits.reshape(-1, vocab_size)` 和 `flat_targets = y.reshape(-1)` |
| 只有重载成功的提示，没有结果文件 | 打印只把内容显示在终端。检查构建 report、`json.dumps`、`write_text` 三步是否都执行 |
| 更新次数超过预计 | 每轮 10 批。`epochs = 10` 会更新 100 次，`epochs = 1000000` 会更新 1000 万次 |
| `Failed to initialize NumPy` | 本次使用纯 PyTorch 张量，重载和验证仍可完成。该提示来自虚拟环境缺少 NumPy |

### 自动化测试

```bash
../.venv/bin/python -m unittest -q test_tokenizer test_dataset test_dataloader
```

本次 14 项测试通过，覆盖 [分词器](../MyLLM/MyTokenizer/test_tokenizer.py)、[数据集](../MyLLM/MyTokenizer/test_dataset.py) 和 [批次加载](../MyLLM/MyTokenizer/test_dataloader.py)。模型重载、两种续写、报告字段和验证损失另行核对。

## 10. 十分钟复习路线

| 用时 | 复习动作 | 对照结果 |
|---|---|---|
| 2 分钟 | 只看“我喜欢学习”，写下 X 和 Y | “我喜欢学”对应“喜欢学习” |
| 2 分钟 | 沿着张量形状找 12 道预测题 | `[3, 4] → [3, 4, 35] → [12, 35]`，目标为 `[12]` |
| 2 分钟 | 手算“我 → 喜”的第一次更新 | 梯度 −0.080952，更新后权重 0.040476 |
| 2 分钟 | 对照“希”和“喜”的分数，解释贪心选择 | 0.388180 略高于 0.387582，所以生成“希” |
| 2 分钟 | 读结果文件，定位 `[0, 0, 22]`，检查两组分数 | 105 对分数，最大绝对差 0，验证损失 2.223334 |

**记住这条具体的线索**　训练时，“我”决定查第 0 行，“喜”告诉损失函数关注第 1 列。训练结束后，输入“我”仍然查第 0 行，但这一次没有标准答案。模型要从 35 列里自己选一个字。
