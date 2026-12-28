# 第一天学习笔记 · 从 Python 基础到语言模型训练样本

**下次打开先做字典任务四。** 打开 [dictionary_practice.py](../MyLLM/dictionary_practice.py)，先用“我喜欢人工智能”测试一次编码。预期得到 `[0, 1, 2, 5, 6, 7, 8]`。如果是 14 个编号，先找一找有几个循环在向同一个列表追加数据。

| 复习主题 | 今天学到了哪里 | 去哪里找 |
|---|---|---|
| 运行环境 | 已运行 Hello World，能区分项目目录和解释器 | [hello.py](../MyLLM/hello.py) · 第 1～2 节 |
| 数值训练 | 已手算梯度和更新参数，待整合损失记录与停止条件 | [operators.py](../MyLLM/operators.py) · 第 3～7 节 |
| 文本与训练样本 | 已练过切片、字频和嵌套词表，待验证完整编码流程 | [list_practice.py](../MyLLM/list_practice.py) · 第 7～8 节 |
| Python 与 Git | 已读概念，下一步用 MyTokenizer 做实践 | 第 9～17 节 · [第二天打卡页](../MiniGPT-NVIDIA-15天学习打卡.html) |

每做一个练习，先回答 **它解决什么问题？它怎样解决这个问题？** 写完再拿一组输入，对比预期与实际输出。下文的示例输出和手算值用于自查，练习是否通过以自己运行的结果为准。

## 第一节 · 终端与项目路径

**解决什么问题？** 终端需要找到正确的脚本。**怎么解决？** 先确认工作目录，再核对文件名和相对路径。

| 想要完成的操作       | 终端命令  |
| -------------------- | --------- |
| 查看当前所在位置     | `pwd`     |
| 查看当前目录中的文件 | `ls`      |
| 进入一个文件夹       | `cd`      |
| 创建一个文件夹       | `mkdir`   |
| 创建一个空文件       | `touch`   |
| 运行 Python 程序     | `python hello.py` |
| 清空终端显示内容     | `clear`   |

### 特殊路径符号

| 符号 | 含义             |
| ---- | ---------------- |
| `/`  | 文件系统根目录   |
| `~`  | 当前用户的主目录 |
| `.`  | 当前目录         |
| `..` | 上一级目录       |

### 遇到过的报错

`can't open file ... [Errno 2] No such file or directory` 表示解释器启动了，但在给定路径找不到脚本。激活虚拟环境不会改变当前目录。

```bash
cd ~/Documents/LLM_study/MyLLM
pwd
ls
source .venv/bin/activate
which python
python hello.py
```

如果仍然找不到文件，检查 VS Code 是否已保存、文件名是否为 `hello.py`。在项目的上一级目录 `LLM_study` 里也能用相对路径 `MyLLM/hello.py` 指向它。

## 第二节 · 虚拟环境与 VS Code

**解决什么问题？** 不同项目可能依赖不同版本的库。**怎么解决？** 每个项目单独创建虚拟环境，让解释器和依赖对应到当前项目。下表是版本隔离的示例。

| 项目      | Python 版本 | PyTorch 版本 |
| --------- | ----------- | ------------ |
| MiniGPT   | 3.10        | 2.2          |
| MiniLLaMA | 3.11        | 2.5          |
| Agent     | 3.12        | 2.6          |

### 工具分工

| 工具    | 作用                         |
| ------- | ---------------------------- |
| Python  | 执行 Python 程序             |
| pip     | 安装和管理第三方 Python 库   |
| venv    | 创建 Python 虚拟环境         |
| Conda   | 管理 Python 环境以及软件依赖 |
| uv      | 管理 Python 版本、项目和依赖 |
| VS Code | 编写、调试和管理代码         |
| Git     | 管理代码的历史版本           |
| Terminal | 执行命令和查看输出 |
| PyTorch | 张量计算和训练神经网络 |
| SSH | 连接远程服务器 |

### 创建前检查

```bash
python3 --version
which python3
python3 -m pip --version
```

### 首次创建

在 `MyLLM` 目录下执行。已有 `.venv` 时，日常只需激活。

```bash
python3 -m venv .venv
```

| 命令组成  | 含义                          |
| --------- | ----------------------------- |
| `python3` | 启动 Python 解释器            |
| `-m`      | 运行指定的 Python 模块        |
| `venv`    | Python 自带的虚拟环境管理模块 |
| `.venv`   | 我们给虚拟环境文件夹取的名字  |

### 文件位置

| 项目内的路径 | 用途 |
|---|---|
| `day_first/first_day.md` | 本笔记 |
| `MiniGPT/` | 参考项目 |
| `MyLLM/` | 自己编写的练习 |
| `MyLLM/.venv/` | 当前项目的虚拟环境 |
| `MiniGPT-NVIDIA-15天学习打卡.html` | 每日任务和记录 |

`.venv` 里的文件各有什么用？

| 文件或目录   | 作用                          |
| ------------ | ----------------------------- |
| `bin`        | 存放 Python、pip 和激活脚本等 |
| `include`    | 存放相关头文件                |
| `lib`        | 存放第三方 Python 库          |
| `pyvenv.cfg` | 记录虚拟环境的基础配置信息    |

### 日常激活与退出

| 操作           | 命令                        |
| -------------- | --------------------------- |
| 创建虚拟环境   | `python3 -m venv .venv`     |
| 激活虚拟环境   | `source .venv/bin/activate` |
| 查看当前解释器 | `which python`              |
| 退出虚拟环境   | `deactivate`                |

| 命令组成   | 作用                     |
| ---------- | ------------------------ |
| `source`   | 在当前终端环境中执行脚本 |
| `.venv`    | 虚拟环境目录             |
| `bin`      | 可执行程序和脚本目录     |
| `activate` | 激活虚拟环境的脚本       |

`which python` 预期显示 `~/Documents/LLM_study/MyLLM/.venv/bin/python`。用 `which pip` 查看安装工具位置，用 `python -m pip list` 查看当前解释器的依赖。

在 VS Code 里选择 `Python: Select Interpreter`，选中项目的 `.venv/bin/python`。可以通过“文件 → 自动保存”减少忘记保存的情况。

| 扩展名称        | 发布者    | 作用                 |
| --------------- | --------- | -------------------- |
| Python          | Microsoft | Python 开发支持      |
| Pylance         | Microsoft | 代码提示、类型检查   |
| Python Debugger | Microsoft | 程序调试             |
| Jupyter         | Microsoft | 交互式实验，后续使用 |

## 第三节 · 变量、类型与精度

**解决什么问题？** 层数、学习率和文本需要不同的操作。**怎么解决？** 用变量保存值，用 `type()` 检查类型，在需要时显式转换。

| 数据类型 | 英文名称       | 示例        | 主要用途                       |
| -------- | -------------- | ----------- | ------------------------------ |
| `int`    | Integer        | `128`       | 保存整数                       |
| `float`  | Floating Point | `0.001`     | 保存小数                       |
| `str`    | String         | `"GPT"`     | 保存文字                       |
| `bool`   | Boolean        | `True`      | 保存真假状态                   |
| `list`   | List           | `[1, 2, 3]` | 保存一组有序数据               |
| `tuple`  | Tuple          | `(1, 2, 3)` | 保存不可修改元素引用的有序数据 |
| `dict`   | Dictionary     | `{"a": 1}`  | 保存键值对应关系               |
| `set`    | Set            | `{1, 2, 3}` | 保存不重复的数据               |

```python
a = 12
b = 0.001
c = "MiniGPT"
d = True

print(type(a))
print(type(b))
print(type(c))
print(type(d))
```

对应输出

```bash
<class 'int'>
<class 'float'>
<class 'str'>
<class 'bool'>
```

```python
num_layers = "12"

num_layers = int(num_layers)

print(num_layers * 2)
```

| 函数      | 作用         | 示例             | 结果    |
| --------- | ------------ | ---------------- | ------- |
| `int()`   | 转换为整数   | `int("12")`      | `12`    |
| `float()` | 转换为浮点数 | `float("0.001")` | `0.001` |
| `str()`   | 转换为字符串 | `str(12)`        | `"12"`  |
| `bool()`  | 转换为布尔值 | `bool(0)`        | `False` |

`int("12")` 可以成功，`int("十二")` 会引发 `ValueError`。没有值时常用 `None` 表示。

### 张量数值精度

下面是张量单个元素的存储量。Python 对象还会占用额外内存。

| 数据类型 | 每个数占用的空间 | 常见用途                   |
| -------- | ---------------- | -------------------------- |
| FP64     | 8 字节           | 高精度科学计算             |
| FP32     | 4 字节           | 常规神经网络计算           |
| FP16     | 2 字节           | 混合精度训练               |
| BF16     | 2 字节           | 大模型训练                 |
| FP8      | 1 字节           | 支持该精度的加速训练与推理 |

## 第四节 · 运算符与条件判断

| 知识点 | 示例 | 读法 |
|---|---|---|
| 变量与赋值 | `weight = 0.8` | 把权重保存为 0.8 |
| 更新 | `weight -= lr * grad` | 从原权重减去学习率与梯度的乘积 |
| 算术 | `0.5 * (y - target) ** 2` | 误差平方后乘以一半 |
| 比较与逻辑 | `loss < 0.01 or step >= 100` | 任意条件成立就为真。两个都要成立用 `and` |
| 成员判断 | `char in vocab` | 检查字典里有没有这个键 |
| 条件分支 | `if / elif / else` | 按顺序判断，执行第一个成立的分支 |
| 遍历 | `for i in range(3)` | 依次取到 0、1、2 |
| 条件循环 | `while loss > 0.01` | 条件为真就继续，记得更新条件或设置退出上限 |
| 循环控制 | `break`、`continue` | 前者退出当前循环，后者跳到下一轮 |

Python 用缩进表示代码属于哪个分支、循环或函数。把空列表建在循环外，才能保留前面每一轮追加的数据。

| 运算符 | 中文含义 | 作用             |
| ------ | -------- | ---------------- |
| `and`  | 并且     | 两个条件同时成立 |
| `or`   | 或者     | 至少一个条件成立 |

| 运算符   | 作用       |
| -------- | ---------- |
| `in`     | 是否存在   |
| `not in` | 是否不存在 |

```python
text = "我正在学习人工智能"

print("人工智能" in text)
print("机器学习" in text)
```

**多个 `if` 独立判断，`elif` 只在前面的条件不成立时才继续判断。**

| 对比             | 多个 if      | if-elif            |
| ---------------- | ------------ | ------------------ |
| 是否独立判断     | 是           | 否                 |
| 能否执行多个分支 | 可以         | 不可以             |
| 适用场景         | 检查多个条件 | 多种情况中选择一种 |

## 第五节 · 循环与训练步数

**解决什么问题？** 训练需要反复计算。**怎么解决？** 用 `for` 限定最大次数，用条件判断和 `break` 提前停止。`range(start, stop, step)` 的结束位置不包含在内。

| 参数    | 含义                 | 默认值   |
| ------- | -------------------- | -------- |
| `start` | 开始位置             | 0        |
| `stop`  | 结束边界，不包含该值 | 必须指定 |
| `step`  | 步长                 | 1        |

| 写法               | 产生的整数序列 |
| ------------------ | -------------- |
| `range(5)`         | 0、1、2、3、4  |
| `range(1, 5)`      | 1、2、3、4     |
| `range(1, 10, 2)`  | 1、3、5、7、9  |
| `range(10, 0, -2)` | 10、8、6、4、2 |

### Epoch、Batch 和 Step

- **Epoch** 表示完整遍历一次训练集。
- **Batch** 表示一次送入模型的一组样本。
- **Step** 在这里指优化器更新一次参数。

1000 条数据，每批 100 条，每批更新一次，每轮有 10 步。训练 5 轮共 50 步。使用梯度累积时，多个批次可以合起来更新一次。

## 第六节 · 线性回归、反向传播与梯度下降

**解决什么问题？** 预测和目标有差距时，需要知道权重和偏置各该怎样调整。**怎么解决？** 前向计算预测与损失，反向沿计算图求偏导，最后用学习率控制每次更新的幅度。

### 先列规则，再推导

- 幂法则给出 $d(u^2)/du=2u$。损失前的 $1/2$ 恰好约掉这个系数。去掉它会让同一位置的梯度加倍，最优点不变。
- 求偏导时固定其他自变量。链式法则把沿路径的局部导数相乘，多条路径的贡献相加。

$$
\hat y=wx+b,\qquad e=\hat y-y,\qquad L=\tfrac12 e^2
$$

$$
\frac{\partial L}{\partial w}
=\frac{\partial L}{\partial e}\frac{\partial e}{\partial \hat y}\frac{\partial \hat y}{\partial w}
=e\cdot 1\cdot x=ex
$$

$$
\frac{\partial L}{\partial b}=e\cdot 1\cdot 1=e,\qquad
w' = w-\eta ex,\quad b'=b-\eta e
$$

```mermaid
flowchart LR
    A["输入 x 与权重 w"] --> B["相乘 wx"]
    B --> C["加上偏置 b"]
    C --> D["减去目标，得到误差 e"]
    D --> E["半平方损失 L"]
    E -.求导.-> F["损失对误差的导数为 e"]
    F --> G["权重梯度 ex"]
    F --> H["偏置梯度 e"]
    style A fill:#dbeafe,color:#111
    style E fill:#fef3c7,color:#111
    style G fill:#bbf7d0,color:#111
    style H fill:#bbf7d0,color:#111
```

### 用自己的数字检查

取输入和目标均为 10，初始权重 0.8、偏置 0.5，学习率 0.01。第一次误差为 −1.5，权重梯度为 −15，偏置梯度为 −1.5。减去负数会让两个参数都变大，预测值也会提高。

| 已更新次数 | 权重 | 偏置 | 预测 | 半平方损失 |
|---|---:|---:|---:|---:|
| 0 | 0.8 | 0.5 | 8.5 | 1.125 |
| 1 | 0.95 | 0.515 | 10.015 | 0.0001125 |
| 2 | 0.9485 | 0.51485 | 9.99985 | 0.00000001125 |

[早期运算符练习](运算符练习-四个任务.md) 只更新权重，使用 0.001 的学习率。上表同时更新两个参数，所以两次练习的结果不同。

### 为什么要保留 loss_history？

先计算并记录当前损失，再与阈值 `1e-7` 比较，达到要求就退出。否则用同一次前向计算的梯度更新两个参数。上表中 **更新两次，记录三次**，因为还记录了初始状态。保留最大步数，避免一直达不到阈值。

把初始值固定，试 `0.001`、`0.005` 和 `0.01`。比较首尾值、最小值、最大值、均值和相邻变化。损失来回震荡时先检查学习率和更新方向。单个样本拟合得好，仍需新样本检验泛化。

## 第七节 · 列表与切片

**解决什么问题？** 需要保留每一步损失或每个词元出现的位置。**怎么解决？** 用列表按顺序追加，允许重复，再用下标或切片读取。

```python
models = ["GPT", "LLaMA", "DeepSeek", "Qwen"]
```

| 元素     | 正向索引 | 负向索引 |
| -------- | -------- | -------- |
| GPT      | 0        | -4       |
| LLaMA    | 1        | -3       |
| DeepSeek | 2        | -2       |
| Qwen     | 3        | -1       |

| 操作 | 写法 | 要点 |
|---|---|---|
| 在末尾增加 | `losses.append(1.5)` | 循环外先创建 `losses = []` |
| 在指定位置插入 | `numbers.insert(2, 3)` | 将 3 插到索引 2 |
| 按值删除 | `models.remove("LLaMA")` | 只删第一个匹配项 |
| 按位置取出 | `last = models.pop()` | 默认移除并返回末项，`pop(1)` 取索引 1 |
| 遍历 | `for loss in losses:` | 每次拿到一个值 |

### 切片

`numbers[start:stop:step]` 和 `range` 一样不含停止位置。设 `numbers = [10, 20, 30, 40, 50, 60]`。

| 切片操作        | 输出结果                   | 含义            |
| --------------- | -------------------------- | --------------- |
| `numbers[0:3]`  | `[10, 20, 30]`             | 获取前三个      |
| `numbers[:3]`   | `[10, 20, 30]`             | 获取前三个      |
| `numbers[2:5]`  | `[30, 40, 50]`             | 获取索引2到4    |
| `numbers[3:]`   | `[40, 50, 60]`             | 从索引3取到末尾 |
| `numbers[:-1]`  | `[10, 20, 30, 40, 50]`     | 去掉最后一个    |
| `numbers[1:]`   | `[20, 30, 40, 50, 60]`     | 去掉第一个      |
| `numbers[::2]`  | `[10, 30, 50]`             | 每隔一个取一个  |
| `numbers[::-1]` | `[60, 50, 40, 30, 20, 10]` | 逆序            |

## 第八节 · 字典、词表与语言模型训练数据

**解决什么问题？** 怎样把一段文字变成能训练模型的数字和目标？**怎么解决？** 统计字频，给不同字符分配稳定编号，再把同一条编号序列错开一位。

```mermaid
flowchart TD
    A["原始文本"] --> B["分词器拆分并查询词表"]
    B --> C["词元编号序列"]
    C --> D["去尾得到输入 X"]
    C --> E["去首得到标签 Y"]
    D --> F["Embedding 查向量"]
    F --> G["模型给出各位置的预测分数"]
    G --> H["训练时计算交叉熵"]
    E --> H
    G --> I["生成时选出下一个编号并解码"]
    style A fill:#dbeafe,color:#111
    style C fill:#fef3c7,color:#111
    style H fill:#bbf7d0,color:#111
    style I fill:#ede9fe,color:#111
```

| 核心概念   | 英文名称                | 解决的问题               |
| ---------- | ----------------------- | ------------------------ |
| 语料库     | Corpus                  | 从哪里获取训练数据       |
| 词元       | Token                   | 将文字拆分成什么单位     |
| 词元化     | Tokenization            | 如何拆分文字             |
| 词表       | Vocabulary              | 如何管理所有词元         |
| 词元编号   | Token ID                | 如何将文字转换成数字     |
| 条件概率   | Conditional Probability | 如何预测下一个词元       |
| 训练样本   | Training Sample         | 如何让模型学习           |
| 上下文窗口 | Context Window          | 模型一次可以参考多少内容 |
| 小批量     | Mini-batch              | 如何高效地训练模型       |

### 分词单位如何决定序列长度

同一句“我喜欢学习人工智能”，切分方法不同，模型看到的序列长度也会改变。

| 切法 | 示例 | 数量 | 取舍 |
|---|---|---:|---|
| 字符 | 我 / 喜 / 欢 / 学 / 习 / 人 / 工 / 智 / 能 | 9 | 实现简单，长词会跨越多个位置 |
| 词语 | 我 / 喜欢 / 学习 / 人工智能 | 4 | 序列短，需处理新词和分词歧义 |
| 子词 | 我 / 喜欢 / 学习 / 人工 / 智能 | 5 | 假想示例，实际由算法和训练语料决定 |

BPE 通过反复合并常见的相邻单元学习词表。以字节为基础并保留所有基础字节时，可以用多个编号表示生僻字符。

| 操作 | 英文   | 功能                       |
| ---- | ------ | -------------------------- |
| 编码 | Encode | 将文本转换为 Token ID 序列 |
| 解码 | Decode | 将 Token ID 序列还原为文本 |

### 任务 1 · 用字典保存模型配置

列表适合按位置取数，字典适合按名字取数。词表用字作键，配置用参数名作键。

```python
config = {"model_name": "MiniGPT", "num_layers": 4, "hidden_size": 128}
config["num_layers"] = 8
config["hidden_size"] = 256
config["batch_size"] = 32
print(config.get("learning_rate", 0.001))  # 键不存在时返回默认值
for key, value in config.items():
    print(key, value)
```

`keys()` 取键，`values()` 取值，`items()` 取键值对，`get()` 可以设置默认值。`del config["batch_size"]` 删除已有键。字典键唯一，再次赋值会覆盖旧值。

### 任务 2～3 · 统计字频并构建词表

第一次见到“人”时分配一个编号。第二次见到它时，次数增加，编号保持不变。用嵌套字典保存这两种信息和经验概率。

```python
text = "我喜欢学习人工智能，人工智能是未来的趋势。"
char_count = {}
for char in text:
    if '\u4e00' <= char <= '\u9fff':
        char_count[char] = char_count.get(char, 0) + 1

total_chars = sum(char_count.values())
vocab = {}
for char, count in char_count.items():
    vocab[char] = {
        "id": len(vocab),
        "count": count,
        "probability": count / total_chars
    }
vocab["<UNK>"] = {"id": len(vocab), "count": 0, "probability": 0.0}
```

这里的范围只覆盖一段常见汉字，过滤了示例中的标点。原文 21 个字符，统计到 19 个汉字，15 种不同汉字。加入 `<UNK>` 后词表大小为 16。空语料没有可统计的汉字，循环不会计算除法，此时不能把频率解释为有效分布。

| 查询 | 结果 | 含义 |
|---|---|---|
| `vocab["人"]["id"]` | 5 | 按首次出现顺序分配的索引 |
| `vocab["人"]["count"]` | 2 | 出现次数 |
| `vocab["人"]["probability"]` | 2/19，约 10.53% | 本段语料的经验频率 |
| `vocab["<UNK>"]["id"]` | 15 | 未知字符共用的编号 |

最初练习里的 9 字小词表正好是这份词表的前 9 个条目。

| Token | Token ID |
| ----- | -------- |
| 我    | 0        |
| 喜    | 1        |
| 欢    | 2        |
| 学    | 3        |
| 习    | 4        |
| 人    | 5        |
| 工    | 6        |
| 智    | 7        |
| 能    | 8        |

### 任务 4.1～4.3 · 编码、重复和未知字符

下面沿用上面的 16 项词表。编码时按原顺序逐个查表，每读一个字符只追加一个编号。

| 测试输入 | 预期编号 | 能检查什么 |
|---|---|---|
| 我喜欢人工智能 | `[0, 1, 2, 5, 6, 7, 8]` | 编号来自词表 |
| 我喜欢我 | `[0, 1, 2, 0]` | 重复的字保留两次，0 是有效编号 |
| 我喜欢编程 | `[0, 1, 2, 15, 15]` | 未知字保留位置 |
| 我喜欢AI | `[0, 1, 2, 15, 15]` | 两个未知英文字符不被过滤 |

后两行编码相同，说明 `<UNK>` 会丢失原字符信息。解码只能返回未知标记。不同模型采用的特殊词元也不同。

| 特殊词元 | 英文含义              | 作用                 |
| -------- | --------------------- | -------------------- |
| `<BOS>`  | Beginning of Sequence | 表示序列开始         |
| `<EOS>`  | End of Sequence       | 表示序列结束         |
| `<PAD>`  | Padding               | 将不同长度的序列补齐 |
| `<UNK>`  | Unknown               | 表示无法识别的词元   |
| `<SEP>`  | Separator             | 分隔不同内容         |
| `<MASK>` | Mask | 遮盖待预测内容，常见于 BERT |

### 任务 4.4 · 从同一份编码得到 X 和 Y

**为什么不需要手工标注每个字？** 原文的下一个词元就是当前位置的目标，这种方式叫自监督学习。长度为 $n$ 的一条序列，在没有额外边界标记时能产生 $n-1$ 个相邻预测任务（$n\ge1$）。

```python
# 沿用任务 2～3 的 vocab
token_ids = []
for char in "我喜欢学习人工智能":
    if char in vocab:
        token_ids.append(vocab[char]["id"])
    else:
        token_ids.append(vocab["<UNK>"]["id"])

X = token_ids[:-1]
Y = token_ids[1:]
for i in range(len(X)):
    print(X[:i + 1], Y[i])
```

| 位置   | 0    | 1    | 2    | 3    | 4    | 5    | 6    | 7    |
| ------ | ---- | ---- | ---- | ---- | ---- | ---- | ---- | ---- |
| 输入 X | 我   | 喜   | 欢   | 学   | 习   | 人   | 工   | 智   |
| 目标 Y | 喜   | 欢   | 学   | 习   | 人   | 工   | 智   | 能   |

输入去掉最后一个字，因为它没有后继标签。目标去掉第一个字，因为第一个位置已经看见“我”，要预测的是“喜”。若事先追加 `<EOS>`，还可让模型学习在“能”之后结束。

位置 2 的输入是“欢”，可见的上下文为“我喜欢”，预测目标是“学”。实际 GPT 用因果掩码限制每个位置只能读取自身及之前的信息，允许同时训练多个位置。

### 词频、条件概率和交叉熵

| 模型 | 问题 |
|---|---|
| 单字频率 | 在整段语料里，“智”出现的比例是多少？ |
| Bigram | 已知上一个字是“工”，下一个字是“智”的概率是多少？ |
| GPT | 给定窗口中的“我喜欢人工”，下一个字是“智”的概率是多少？ |

词表中的 `probability` 给出语料频率。模型根据上下文输出分数，经过 Softmax 得到条件概率。单个位置的交叉熵为 $L=-\ln p_{\text{正确词元}}$。若正确答案的概率从 0.05 提高到 0.85，损失会从约 2.996 降到 0.163。

### 今天的代码排查记录

| 现象 | 原因 | 修正与验证 |
|---|---|---|
| 两个切片长度不同 | 第一次切片覆盖了原列表 | 从同一个原序列分别切片，核对 9、8、8 |
| 打印正确，存下来的列表却为空 | `print` 只展示结果 | 用 `append` 保存，再检查长度 |
| 输入遇到生字时报 KeyError | 汉字范围判断不能保证词表有这个字 | 在查 ID 前检查 `char in vocab` |
| 已知字符可能被编码两次 | 两个循环向同一列表追加 | 只保留一次编码，已知和未知分支每次只追加一个编号 |
| 修改文字后 X、Y 没变 | `tokens_ids` 被手写固定，和 `token_ids` 是两个变量 | 从实际编码结果切片，换一组输入重新验证 |

### 课程回看

- [李沐 8.2 从文本到词元](https://zh.d2l.ai/chapter_recurrent-neural-networks/text-sequence.html) · 对照自己的词表，解释字符、词元和编号。
- [李沐 8.3 语言模型](https://zh.d2l.ai/chapter_recurrent-neural-networks/language-model.html) · 重点看序列划分和错位标签。

## 第九节 · 字符串 str

字符串保存文字。下标从 0 开始，切片包含左边界，跳过右边界。

```python
text = "我喜欢人工智能"
print(len(text))       # 7
print(text[0])         # 我
print(text[-1])        # 能
print(text[:3])        # 我喜欢
print(text.find("人工"))  # 3，找不到时返回 -1
print("智能" in text)   # True
```

字符串不能原地修改。要保留处理结果，需要接住方法返回的新字符串。

```python
raw = "  I love AI  "
clean = raw.strip().lower()          # "i love ai"
words = clean.split()                # ["i", "love", "ai"]
sentence = " ".join(words)           # "i love ai"
changed = sentence.replace("ai", "Python")
print(f"处理结果为 {changed}")
```

`strip()` 只去掉首尾空白。`split()` 默认按空白拆分，所以 `"我喜欢人工智能".split()` 只得到一个元素。按汉字编码时可以直接遍历字符串。处理代码语料时要保留有意义的大小写和缩进。

## 第十节 · 元组与集合

| 类型 | 例子 | 什么时候用 |
|---|---|---|
| 字符串 str | `"我喜欢我"` | 保存原文 |
| 列表 list | `[0, 1, 2, 0]` | 保留编号的顺序和重复出现的位置 |
| 字典 dict | `{"我": 0, "喜": 1}` | 根据字符查询编号，键唯一 |
| 元组 tuple | `(32, 128, 768)` | 把几个值放在一起，创建后不能替换其中的元素 |
| 集合 set | `set("我喜欢我")` | 去重、比较成员，不依赖遍历顺序 |

```python
shape = (32, 128, 768)
B, T, C = shape  # 解包，分别得到批量大小、序列长度和隐藏维度
old = set("我喜欢人工智能")
new = set("我喜欢编程")
unknown = new - old  # 包含“编”和“程”，显示顺序不固定
```

集合并集用 `old | new`，交集用 `old & new`，添加元素用 `old.add("学")`。空集合写成 `set()`，空字典写成 `{}`。如果希望编号可以复现，建词表时应按首次出现顺序或明确的排序分配 ID。

## 第十一节 · 函数 def

函数把可以重复使用的步骤放在一起。读一个函数时，先找它接收什么参数，再看它返回什么结果。

```python
def predict(x, weight=0.8, bias=0.5):
    return weight * x + bias

y = predict(10)             # 使用默认参数，得到 8.5
loss = 0.5 * (y - 10) ** 2  # 得到 1.125
print(y, loss)
```

- `print(y)` 把值显示在终端。`return y` 结束本次函数调用，把值交给调用者。
- 函数执行到结尾也没有返回值时，调用结果是 `None`。
- `return y, loss` 会返回一个元组，调用者可以用 `prediction, error_loss = 函数名(...)` 解包。
- 函数内部定义的局部变量通常只在函数内部使用。把所需数据作为参数传入，便于单独测试。

### 从字典任务四到可复用的编码器

下面是独立示例，使用一份新的小词表。ID 只在对应的词表里有意义。这里的未知词元编号为 3，之前含 15 个汉字的练习词表中为 15。

```python
vocab = {"我": {"id": 0}, "喜": {"id": 1}, "欢": {"id": 2}}
vocab["<UNK>"] = {"id": len(vocab)}

def encode(text, vocab):
    token_ids = []
    for char in text:
        if char in vocab:
            token_ids.append(vocab[char]["id"])
        else:
            token_ids.append(vocab["<UNK>"]["id"])
    return token_ids

ids = encode("我喜欢我", vocab)  # [0, 1, 2, 0]
X = ids[:-1]                   # [0, 1, 2]
Y = ids[1:]                    # [1, 2, 0]
for i, target in enumerate(Y):
    print(X[:i + 1], target)
```

最后一行会依次展示 `[0] → 1`、`[0, 1] → 2`、`[0, 1, 2] → 0`。两次“我”共享编号 0，同时各自占一个位置。判断字符存在与否要用 `char in vocab`，因为有效编号 0 在条件判断中也会被当作假。

```mermaid
flowchart TD
    A["依次读取字符"] --> B{"词表中有这个字符吗？"}
    B -->|有| C["取字符的编号"]
    B -->|没有| D["取未知词元的编号"]
    C --> E["追加到同一个列表"]
    D --> E
    E --> F{"还有字符吗？"}
    F -->|有| A
    F -->|没有| G["返回完整编号列表"]
    G --> H["X 去掉最后一个编号"]
    G --> I["Y 去掉第一个编号"]
    style A fill:#dbeafe,color:#111
    style B fill:#fef3c7,color:#111
    style E fill:#ede9fe,color:#111
    style G fill:#bbf7d0,color:#111
```

## 第十二节 · 类与对象 class

函数适合表达一个操作。需要让多个操作共享一组数据时，可以用类把它们组织起来。比如一个 `Bit` 保存自己的值，模型对象也可以保存自己的权重与偏置。

```python
class LinearModel:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def forward(self, x):
        return self.weight * x + self.bias

model1 = LinearModel(0.8, 0.5)
model2 = LinearModel(0.3, 0.2)
print(model1.forward(10))  # 8.5
print(model2.forward(10))  # 3.2
```

| 名称 | 如何理解 |
|---|---|
| 类 `LinearModel` | 定义这一类对象保存哪些数据、能做哪些事 |
| 实例 `model1` | 根据类创建的一个具体对象 |
| `__init__` | 创建实例时自动调用的初始化方法 |
| `self` | 当前实例。调用 `model1.forward(10)` 时，Python 自动把 `model1` 传给 `self` |
| 属性 `self.weight` | 当前对象保存的权重 |
| 方法 `forward` | 使用当前对象的参数完成预测 |

### 继承与 PyTorch

```python
import torch.nn as nn

class TorchLinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)
```

`nn.Module` 提供参数管理等功能。`super().__init__()` 先初始化父类，再把线性层赋给 `self.linear`，PyTorch 就能登记这个子模块。实际使用时一般写 `model(x)`，由框架调用 `forward`。这里的输入需要是形状合适的张量。

## 第十三节 · 模块与包

**模块让一个文件里写好的功能可以从另一个文件中调用。** 最常见的 Python 模块是一个 `.py` 文件。包可以把相关模块放在同一命名空间下。

例如，在同一个目录中放两个文件。前面已经定义过 `LinearModel`，现在把它的类定义放进 `model.py`，把创建模型和执行预测的代码放进 `main.py`。

```python
# main.py
from model import LinearModel

def main():
    model = LinearModel(0.8, 0.5)
    print(model.forward(10))

if __name__ == "__main__":
    main()
```

执行 `python main.py` 会打印 8.5。其他文件执行 `import main` 时，Python 会执行模块顶层的代码，但上面的条件为假，因此不会自动调用 `main()`。这能避免导入工具函数时意外启动训练。

| 导入方式 | 调用示例 | 含义 |
|---|---|---|
| `import math` | `math.sqrt(16)` | 通过模块名查找函数 |
| `from math import sqrt` | `sqrt(16)` | 直接使用导入的名字 |
| `import math as m` | `m.sqrt(16)` | 在当前文件里使用别名 |

```mermaid
flowchart TD
    A["main.py 启动程序"] --> B["tokenizer.py 编码与解码"]
    A --> C["dataset.py 构建 X 和 Y"]
    A --> D["train.py 执行训练"]
    D --> E["model.py 定义模型"]
    D --> F["config.py 读取配置"]
    style A fill:#dbeafe,color:#111
    style D fill:#ede9fe,color:#111
    style E fill:#bbf7d0,color:#111
```

把这些模块放在带有 `__init__.py` 的 `myllm/` 目录中，就可以建立常规包，从项目根目录使用 `from myllm.model import LinearModel`。Python 模块组织代码，PyTorch 的 `nn.Module` 组织神经网络层与参数。同一个 `model.py` 可以定义多个神经网络模块。

## 第十四节 · 文件读写与 JSON

把文本存在文件里，换一篇文章时就不用改程序了。相对路径默认从运行命令时的工作目录开始查找。遇到文件找不到时，先用终端的 `pwd` 确认当前位置。

```python
with open("data.txt", "r", encoding="utf-8") as file:
    text = file.read()
```

`with` 会在离开代码块时关闭文件。大文件可以在块内用 `for line in file:` 逐行读取。

| 模式 | 含义 |
|---|---|
| `r` | 读取已有文件 |
| `w` | 写入，已有文件会被清空 |
| `a` | 在末尾追加，适合训练日志 |
| `rb`、`wb` | 以二进制方式读、写，不指定文本编码 |

```python
import json

config = {"num_layers": 6, "hidden_size": 128}
with open("config.json", "w", encoding="utf-8") as file:
    json.dump(config, file, ensure_ascii=False, indent=4)

with open("config.json", "r", encoding="utf-8") as file:
    loaded = json.load(file)

print(loaded == config)  # True
```

`dump` 写入文件，`load` 从文件读取。用同样方法可以保存词表。模型训练后要保留原来的字符与 ID 映射，否则推理时可能查到错误的向量。

## 第十五节 · 异常处理

```python
try:
    with open("data.txt", "r", encoding="utf-8") as file:
        text = file.read()
except FileNotFoundError:
    print("请检查 data.txt 的路径")
else:
    print(len(text))
```

读取失败时进入 `except`。只有读取成功才会进入 `else`，因此不会在失败后继续使用尚未创建的 `text`。

| 报错 | 先检查什么 |
|---|---|
| SyntaxError / IndentationError | 括号、引号、冒号和缩进 |
| NameError | 变量是否先定义，`tokens_ids` 和 `token_ids` 是否混用 |
| TypeError / ValueError | 参数类型和值是否符合要求 |
| IndexError | 列表下标是否越界 |
| KeyError | 字典中能否找到该键 |
| FileNotFoundError | 文件名、路径和工作目录 |
| ModuleNotFoundError | 导入名、当前解释器和虚拟环境 |

## 第十六节 · 常用进阶语法

```python
squares = [i ** 2 for i in range(5)]  # [0, 1, 4, 9, 16]

for i, char in enumerate("我喜欢"):
    print(i, char)  # 同时取得下标和元素

X, Y = [0, 1, 2], [1, 2, 0]
for x, y in zip(X, Y):
    print(x, y)     # 按位置配对，默认在最短序列结束时停止

def batches():
    for i in range(3):
        yield i     # 暂停，等下一次请求时继续

for batch in batches():
    print(batch)
```

列表推导式一次构造列表。生成器可以按需提供数据。处理大量文本时，配合逐行读取可以减少一次装入内存的数据量。

## 第十七节 · Git 版本控制

Git 在本地记录项目的版本，GitHub 可以托管远程仓库。即使没有联网，也可以在本地查看修改、创建提交和切换分支。

### 一次修改怎样变成一个版本

```mermaid
flowchart LR
    A["工作区：编辑文件"] -->|git add| B["暂存区：选好本次修改"]
    B -->|git commit| C["本地仓库：记录版本"]
    C -->|git push| D["远程仓库：共享版本"]
    D -->|git fetch| E["本地的远程跟踪分支"]
    E -->|git merge| C
    style A fill:#dbeafe,color:#111
    style B fill:#fef3c7,color:#111
    style C fill:#bbf7d0,color:#111
    style D fill:#ede9fe,color:#111
```

**在 VS Code 里保存、用 Git 提交、推送到 GitHub 是三个独立动作。** 执行 `git add` 后又改了文件，新改动需要再次暂存才会进入下次提交。

### 第一次使用与日常操作

下面是命令示例，按场景选用。在项目目录中先运行 `git status`。如果已有仓库，直接使用现有仓库。只有准备创建独立仓库时才执行 `git init -b main`。从远程项目开始则用 `git clone 仓库地址`。

| 命令 | 解决的问题 |
|---|---|
| `git --version` | 是否安装了 Git |
| `git status` | 我在哪个分支，改了哪些文件 |
| `git diff` | 已跟踪文件中还有哪些修改未暂存 |
| `git add dictionary_practice.py` | 把指定文件的当前修改放进暂存区 |
| `git diff --staged` | 下一次提交具体会包含什么 |
| `git commit -m "处理未知词元并构建预测目标"` | 把暂存的内容记录为本地版本 |
| `git log --oneline` | 查看提交历史 |
| `git show 提交编号` | 查看某一次提交的具体内容 |
| `git restore --staged 文件名` | 在已有提交的仓库中撤销暂存，保留工作区修改 |

### 分支实验

假设主分支名为 `main`，且已有一次提交。先用 `git status` 确认当前修改已妥善处理。

```bash
git switch -c tokenizer-experiment
# 在实验分支上编辑并测试文件
git add dictionary_practice.py
git diff --staged
git commit -m "保留未知字符在序列中的位置"
git switch main
git merge tokenizer-experiment
```

合并时如果两边改到了同一处，Git 可能要求解决冲突。先看 `git status`，逐处确认要保留的内容，测试后再暂存并完成合并。

### 连接 GitHub

用 `git remote -v` 检查当前仓库连接的地址。以下示例假设远程仓库为空，本地分支为 `main`，且还没有名为 `origin` 的远程地址。请用自己的实际地址替换示例。

```bash
git remote add origin https://github.com/用户名/MyLLM.git
git push -u origin main
```

以后用 `git push` 推送新提交。`git fetch` 获取远程更新，`git pull` 会获取更新并尝试整合到当前分支。换到 GPU 服务器时，可以克隆仓库后单独配置环境、数据集和模型权重。

### 哪些文件不适合直接提交

在项目根目录的 `.gitignore` 中按项目需要选择以下规则。

```gitignore
.venv/
__pycache__/
*.pyc
.DS_Store
.env
*.pem
*.key
data/
checkpoints/
outputs/
*.pt
*.pth
*.safetensors
```

只忽略确实不需要跟踪的目录。小型练习样本需要共享时，可以放在单独的 `examples/` 目录。忽略规则不会自动移除已跟踪文件或清除提交历史。提交前检查暂存内容，避免上传密码和密钥。训练数据和模型权重另行备份。

## 第二天 · 把今天的知识用到项目里

上午先补齐字典任务四，再把相同的代码整理成 MyTokenizer。下午和晚上按原计划学习张量、梯度与模型训练。下表共 10 小时，具体打卡以 [11 天学习计划](../MiniGPT-NVIDIA-15天学习打卡.html) 为准。

| 时间 | 要解决的问题 | 动手验证 |
|---|---|---|
| 08:00–09:00 | 文字怎样变成训练样本？ | 完成任务 4.1～4.4，检查重复字、未知字和标签错位 |
| 09:00–11:00 | 换一份文本怎样复用代码？ | 把文本统计并入 MyTokenizer，用函数、类、模块和 JSON 保存与重载词表 |
| 11:00–12:00 | 怎样查回前一个版本？ | 检查忽略规则、差异、提交记录，练习分支与合并 |
| 13:00–15:00 | 怎样一起处理多条序列？ | 在本机核对 PyTorch，练习形状、切片、广播和设备 |
| 15:00–16:00 | 参数如何影响损失？ | 先写出矩阵乘法的结果形状，再手算第六节的两个梯度 |
| 16:00–17:00 | 怎样验证自动求导？ | 用 backward 对照手算，比较清零与累积梯度 |
| 19:00–21:00 | 损失为何变化？ | 训练线性回归，记录学习率实验，做一次三分类交叉熵对照 |

### MyTokenizer 自查

- [ ] 4.1 用同一份词表把“我喜欢人工智能”编码为编号列表。
- [ ] 4.2 用“我喜欢我”确认重复出现的“我”都保留编号 0。
- [ ] 4.3 只保留一个编码循环，用“我喜欢编程”测试两个未知字符是否都保留位置。
- [ ] 4.4 从同一份编码结果切出 X 和 Y，逐位置打印上下文和下一个编号。7 个词元应得到 6 个预测位置。
- [ ] 从 TXT 读取文本，统计词频，把建词表、编码和解码封装为函数。
- [ ] 用类保存词表，拆分模块，用 JSON 保存并重新加载词表。
- [ ] 验证已知文字编码再解码后与原文相同。多个未知字符共用同一编号时，只能还原为未知标记。
- [ ] 使用 Git 查看修改、暂存并提交一次通过测试的版本。

自测时试着解释三个问题。为什么编码时要保留重复字符？为什么导入模型文件后不应该自动开始训练？为什么保存文件后还要执行 `git add` 和 `git commit`？

### 下次实验记录模板

- **解决什么问题？** 哪个输入会触发困难，期望得到什么？
- **怎么解决？** 输入、关键计算和输出各是什么？
- **如何验证？** 记录实际结果、与预期的差异和下一步。
