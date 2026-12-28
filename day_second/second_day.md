# 第二天学习笔记 · 从字符分词器到训练数据与参数更新

[第一天笔记](../day_first/first_day.md) · [11 天打卡页](../MiniGPT-NVIDIA-15天学习打卡.html) · [MyTokenizer 源码](../MyLLM/MyTokenizer/)

**本次结果**　训练数据已合并到本地 `main`，版本为 `61ae8eb`。可直接回看 [分支合并](#6-git-分支与快进合并) · [张量与滑动窗口](#7-张量与训练数据) · [自动求导](#8-自动求导与梯度清零) · [训练和交叉熵](#9-线性回归与交叉熵) · [复习速查](#10-复习速查)。

| 进度 | 内容 | 可以复查的结果 |
|---|---|---|
| 已练习 | 字典任务 4.4、错位标签与上下文 | 9 个字产生 8 个预测位置，末对为“智 → 能” |
| 已实现 | MyTokenizer 读取、清洗、统计、建表、编码、解码与 JSON 保存加载 | 64 个字符清洗后剩 55 个，词表有 35 项 |
| 已实现 | 模块拆分与第一组自动化测试 | 建表、编码、解码共 3 个测试 |
| 已提交 | 本地 Git 仓库，分支 `main` | 首次提交 `ddfce68`，10 个文件，1141 行新增内容 |
| 已合并 | `feature/training-data` 快进合并到 `main` | `61ae8eb` 新增 `training_data.py`，两个分支指向相同 |
| 已练习 | PyTorch 张量、自动求导、线性回归和交叉熵 | 15 个窗口，120 个预测位置。线性回归更新 2 次，记录 3 次损失 |

> 复习时从每一节要解决的问题出发，沿着代码逐块看输入和输出。同一小节的代码按顺序衔接，数值示例做了适当舍入。

## 1. 训练时为什么要把标签错开一位？

**问题**　给模型“我喜欢人工智”，为什么生成结果能是整句“我喜欢人工智能”，训练的最后一个目标却只有“能”？

**做法**　生成时把新预测的“能”追加到已有前缀。训练时，原文中下一个字已经给出了答案。用同一条序列切出输入和目标，能同时利用多个位置的答案。

| 位置 i | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 输入 X | 我 | 喜 | 欢 | 人 | 工 | 智 |
| 目标 Y | 喜 | 欢 | 人 | 工 | 智 | 能 |

### 拼接 A · 先构造两个等长列表

```python
token_ids = [0, 1, 2, 5, 6, 7, 8]  # 仅用于手算，项目中由 encode 返回
X = token_ids[:-1]
Y = token_ids[1:]
```

### 拼接 B · 逐位置看上下文

```python
for i in range(len(X)):
    context = X[:i + 1]
    target = Y[i]
    print(context, "→", target)
```

当 `i = 2`，上下文是 `[0, 1, 2]`，目标是 `5`，也就是“我喜欢 → 人”。切片右边界不包含在内，所以要写 `i + 1`。目标已经移位，直接用 `Y[i]`。

**怎样检查？** 长度相等只能证明位置数相同。把 `Y` 错写成 `X` 也会等长，却可能教模型复制输入。对原始序列逐个核对 `X[i] == token_ids[i]` 和 `Y[i] == token_ids[i + 1]`。至少要有两个词元，才有一个监督位置。普通的 `zip(X, Y)` 遇到不等长列表时会在较短的一侧结束。

[字典练习](../MyLLM/dictionary_practice.py) 末尾的新循环正确地使用了 `X[:i + 1]`。前面还留着旧循环，`input_text[:len(X)]` 每次都显示相同的前缀。复习时可对照两处输出，再清理旧代码。

```mermaid
flowchart LR
    A["原文的 7 个编号"] --> B["X 去掉末项"]
    A --> C["Y 去掉首项"]
    B --> D["因果掩码限制当前可见范围"]
    D --> E["每个位置预测下一个词元"]
    E --> F["与 6 个目标分别计算损失"]
    C --> F
    style A fill:#dbeafe,color:#111
    style D fill:#fef3c7,color:#111
    style F fill:#bbf7d0,color:#111
```

在这个练习里，我们用切片展示每个位置能看到的前缀。GPT 训练时通常用因果掩码并行处理这些位置。若要训练首字和结束位置，可加入 `<BOS>`、`<EOS>`。当前分词器只实现了 `<UNK>`。

## 2. MyTokenizer 怎样把一份 TXT 变成词表？

[训练文本](../MyLLM/MyTokenizer/data.txt) · [最初的脚本](../MyLLM/MyTokenizer/main.py) · [保存的词表](../MyLLM/MyTokenizer/vocab.json)

### 2.1 读取和清洗

**问题**　在 VS Code 里运行脚本时，`data.txt` 明明和脚本放在一起，为什么仍然报 `FileNotFoundError`？

**做法**　`open("data.txt")` 从进程的工作目录找文件。用 `Path(__file__).resolve().parent` 定位脚本所在目录，再把完整路径传给读取函数。只计算了 `data_path` 却仍调用 `open("data.txt")`，路径问题依旧存在。

下面的小块可放在与 `data.txt` 同目录的练习脚本中。交互式终端里没有脚本路径，可以先用 `pwd` 确认工作目录。

```python
from pathlib import Path

folder = Path(__file__).resolve().parent
raw = (folder / "data.txt").read_text(encoding="utf-8")
cleaned = raw.strip().replace("。", "").replace("\n", "")
print(repr(raw))
print(len(raw), len(cleaned), len(raw) - len(cleaned))
```

原文 5 行，共 64 个字符。去掉 5 个句号、4 个换行符，剩 55 个字符。`strip()` 只处理首尾空白。字符串不可原地修改，下一步要继续使用上一步的结果。

**工程取舍**　清洗规则服务于当前纯汉字统计练习。直接去掉句号和换行会把不同句子拼起来。第 7.5 节先按行拆句，再分别清洗，避免同一个窗口跨过句子边界。

### 2.2 计数、概率与独立校验

**问题**　同一个字要有固定编号，也要能不断累计次数。编号和次数如何同时保存？

**做法**　先用 `get` 统计次数，再按首次出现顺序用 `enumerate(counts.items())` 分配编号。把编号、次数、概率分别存入嵌套字典。接在上一块后面运行以下两步。

```python
counts = {}
for char in cleaned:
    counts[char] = counts.get(char, 0) + 1

total = sum(counts.values())
print(total == len(cleaned), len(counts) == len(set(cleaned)))
```

```python
vocab = {}
for index, (char, count) in enumerate(counts.items()):
    vocab[char] = {"id": index, "count": count, "probability": count / total}

vocab["<UNK>"] = {"id": len(vocab), "count": 0, "probability": 0.0}
id_to_char = {info["id"]: char for char, info in vocab.items()}
```

| 字符 | ID | 次数 | 经验概率 |
|---|---:|---:|---:|
| 我 | 0 | 3 | 5.45% |
| 学 | 3 | 4 | 7.27% |
| 能 | 8 | 4 | 7.27% |
| 型 | 33 | 1 | 1.82% |
| `<UNK>` | 34 | 0 | 0.00% |

**三个数量分别回答三个问题。** 55 表示文本有多长，34 表示不同字符有多少种，35 表示加上未知标记之后模型需要多少个编号。`len(set(cleaned))` 适合验证种类数，不能靠集合的遍历顺序保证 ID 稳定。

**今天抓到的计数错误**　写成 `counts[char] += counts.get(char, 0) + 1` 时，已有次数会加两遍。“学”出现四次，错误轨迹是 1、3、7、15。正确轨迹是 1、2、3、4。即使统计错了，错误的各项次数除以错误总数，概率之和仍可能为 1，所以还要用原始长度和手工样本独立检查。

概率总和只需在循环结束后计算一次。非空语料可以用 `math.isclose(sum(probabilities.values()), 1.0)` 检查。显示百分比用 `.2%`，保留原值参与后续运算。空语料没有可归一化的字频分布，当前 `pipeline.py` 会在首次建表前拒绝空文本。

### 2.3 编码、解码与信息损失

```mermaid
flowchart LR
    A["我喜欢编程"] --> B["encode 逐字查正向词表"]
    B --> C["0, 1, 2, 34, 34"]
    C --> D["decode 逐个查反向词表"]
    D --> E["我喜欢 + 两个未知标记"]
    style B fill:#dbeafe,color:#111
    style C fill:#fef3c7,color:#111
    style D fill:#ede9fe,color:#111
```

| 输入 | 用项目词表编码 | 再解码 |
|---|---|---|
| 我喜欢人工智能 | `[0, 1, 2, 5, 6, 7, 8]` | 我喜欢人工智能 |
| 我我我 | `[0, 0, 0]` | 我我我 |
| 我喜欢编程 | `[0, 1, 2, 34, 34]` | `我喜欢<UNK><UNK>` |
| 空字符串 | `[]` | `""` |

编码时每个字符只追加一次，保留所有重复位置。解码时先把查到的字符收进列表，再在循环外执行 `return "".join(chars)`。两个生字都变成 34，解码时就无法区分原字。这是当前编码规则的限制。

## 3. 类、文件和模块如何连接？

### 3.1 对象里保存什么？

**问题**　两个分词器使用不同词表时，怎样避免一个对象改了另一个对象的数据？

**做法**　`__init__` 为每个实例创建自己的字典。需要跨多次调用使用的词表放在 `self.vocab`，只服务一次编码的 `token_ids` 放进方法内部。每次 `build_vocab` 都会重新计数和编号，已经与模型配套的词表应保存下来。

| 模块 | 输入与输出 | 职责 |
|---|---|---|
| [text_processing.py](../MyLLM/MyTokenizer/text_processing.py) | 路径 → 原文 → 清洗后字符串 | `read_text`、`clean_text` |
| [tokenizer.py](../MyLLM/MyTokenizer/tokenizer.py) | 文本 ↔ ID 列表 | `MyTokenizer` 建表、编码和解码 |
| [tokenizer_json.py](../MyLLM/MyTokenizer/tokenizer_json.py) | 内存词表 ↔ JSON 文件 | `JsonTokenizer` 继承前一个类，增加保存与加载 |
| [pipeline.py](../MyLLM/MyTokenizer/pipeline.py) | 两个路径 → 分词器对象、状态文字 | 决定复用或新建词表 |
| [run_tokenizer.py](../MyLLM/MyTokenizer/run_tokenizer.py) | 测试文本 → 终端输出 | 运行入口 |
| [test_tokenizer.py](../MyLLM/MyTokenizer/test_tokenizer.py) | 固定样例 → 断言结果 | 自动化测试 |

[main.py](../MyLLM/MyTokenizer/main.py) 保留了早期练习。现在从 `run_tokenizer.py` 启动项目。原计划中的文本统计已经整合到 `MyTokenizer.build_vocab`，无需额外复制一份到 `text_counter.py`。

### 3.2 如何在新进程里保住原来的编号？

```mermaid
flowchart TD
    A["run_tokenizer.py"] --> B["load_or_build"]
    B --> C{"vocab.json 已存在？"}
    C -->|有| D["load_vocab 读取已有编号"]
    C -->|无| E["读取与清洗 data.txt"]
    E --> F["build_vocab 统计并编号"]
    F --> G["save_vocab 保存 JSON"]
    G --> H["返回 tokenizer 和状态文字"]
    D --> H
    H --> I["调用 encode 和 decode"]
    style C fill:#fef3c7,color:#111
    style H fill:#bbf7d0,color:#111
```

- `json.dump` 把正向词表写到文件。`ensure_ascii=False` 让中文可直接阅读，`indent=2` 控制缩进。
- `json.load` 恢复字典。JSON 对象的键只能是字符串，直接保存反向表会把整数键 0 变成字符串 `"0"`。用正向表里保存的整数 `id` 重建反向表，同时恢复次数、概率和总数。
- 现在项目里已有 `vocab.json`。之后改了 `data.txt`，普通启动仍会优先加载旧词表。需要更新时用新文件名保存新版本，并确认对应模型使用同一套编号。

**复现实验**　在终端执行下面一小组命令。`if __name__ == "__main__"` 让导入时跳过主程序。

```bash
cd ~/Documents/LLM_study/MyLLM/MyTokenizer
source ../.venv/bin/activate
python -c "import run_tokenizer"
python run_tokenizer.py
```

预期导入时没有测试输出，直接运行才显示词表大小和往返结果。

## 4. 自动化测试怎样发现改坏的功能？

**问题**　程序成功运行并不保证结果正确。甚至 `OK` 也可能只说明没有发现任何测试。

**做法**　先准备固定输入和独立算出的预期值，再执行函数，最后用断言比较。每个测试前，`setUp()` 都用“我喜欢人工智能”建立新词表，彼此不共享上一次的修改。

| 比较项 | 正式词表 | 测试词表 |
|---|---:|---:|
| 不同汉字 | 34 | 7 |
| “人”的编号 | 5 | 3 |
| `<UNK>` 的编号 | 34 | 7 |
| 词表总大小 | 35 | 8 |

两份语料中“人”第一次出现的顺序不同。项目语料在“人”之前还出现了“学”和“习”。测试期望值要根据测试自己的语料确定。

### 4.1 已有的三个测试

| 方法 | 验证条件 |
|---|---|
| `test_build_vocab` | 词表大小 8，“我”的编号 0、次数 1、概率约 1/7，包含未知标记 |
| `test_encode` | “我喜欢”得到 `[0, 1, 2]` |
| `test_decode` | `[3, 4, 5, 6]` 还原为“人工智能” |

在 `MyTokenizer` 目录中运行以下命令。

```bash
python -m unittest -v test_tokenizer
```

| 结果 | 含义 | 下一步 |
|---|---|---|
| `Ran 3 tests` 和 `OK` | 三个测试均通过 | 检查还有哪些情况没有覆盖 |
| `FAIL` | 断言不成立 | 对比实际值和预期值，检查测试数据 |
| `ERROR` | 测试遇到意外异常 | 从回溯最后几行定位文件和行号 |
| `Ran 0 tests` 和 `OK` | 没有执行测试 | 检查文件、方法命名与入口缩进 |

今天踩过的坑是把入口写进类体，导致直接运行时类还没定义完就启动了测试。已修正。入口要放到文件末尾、类外面。

```python
if __name__ == "__main__":
    unittest.main(verbosity=2)
```

### 4.2 测试覆盖范围

已有的 3 项测试覆盖建表、编码和解码。本次合并按计划跳过自动化测试，未新增或重跑。以下情况没有单独的测试用例。

- 已知文字往返、重复字符和空字符串。
- “我编”在测试词表中编码为 `[0, 7]`，解码为 `我<UNK>`。
- 保存 JSON 后用新对象加载，并比较正反向词表。
- 流水线按词表是否存在选择建表或加载，以及滑动窗口的边界情况。

## 5. 第一次 Git 提交 · 已完成

**问题**　怎样留住今天能运行的代码，以后还能看清改了什么？

**做法**　用 Git 暂存要保留的文件，再把暂存内容记录为本地版本。VS Code 保存会改动工作区。执行 `git add` 后又修改的内容，需要再次暂存才能进入提交。

```mermaid
flowchart LR
    A["工作区的文件"] -->|git add| B["暂存区"]
    B -->|git commit| C["本地提交 ddfce68"]
    C -.->|可选 git push| D["远程仓库"]
    style A fill:#dbeafe,color:#111
    style B fill:#fef3c7,color:#111
    style C fill:#bbf7d0,color:#111
```

| 记录项 | 第一次提交时的实际情况 |
|---|---|
| 仓库根目录 | `~/Documents/LLM_study/MyLLM/MyTokenizer` |
| 首次提交时的分支与版本 | `main` · `ddfce68` |
| 提交说明 | `feat: 完成MyTokenizer字符级分词器` |
| 文件范围 | 7 个 Python 文件、`.gitignore`、`data.txt`、`vocab.json` |
| 远程仓库 | 整理笔记时尚未配置 |

[.gitignore](../MyLLM/MyTokenizer/.gitignore) 过滤缓存、虚拟环境、密钥文件、模型权重和训练输出。当前的小样本和词表随项目提交，方便复现。忽略规则不会清除已经被跟踪的文件，也无法擦除历史提交。

### 今天遇到的三个提示

| 终端提示 | 原因 | 怎样处理 |
|---|---|---|
| `Untracked files` | Git 发现了尚未跟踪的文件 | 检查内容，按需暂存 |
| `fatal: not a git repository` | 当时停在 `LLM_study` 或 `MyLLM`，Git 只向当前和父目录找仓库 | 进入 `MyLLM/MyTokenizer`，不要在上级重复初始化 |
| `main does not have any commits yet` | 首次提交还没成功 | 先用 `git status` 核对暂存区，成功提交后再查历史 |

**以后分开查两个路径。** `which python` 回答“用的是哪个解释器”，`git rev-parse --show-toplevel` 回答“操作的是哪个仓库”。终端前面的 `(.venv)` 只能说明环境已激活。

## 6. Git 分支与快进合并

[本次新增的 training_data.py](../MyLLM/MyTokenizer/training_data.py) · [分词器项目](../MyLLM/MyTokenizer/)

**要解决的问题**　第一版能把文字变成编号。第二版要把编号做成训练样本，同时保留能回看的第一版。

**做法**　开发分支先记录新文件，确认与主分支的差异后，再让主分支指向已经提交的版本。粗略看，提交记录保存了“改了什么”，分支名记录了“我目前用哪个版本”。

### 6.1 这次实际发生的变化

| 时点 | `main` | `feature/training-data` | 当前分支 |
|---|---|---|---|
| 首次提交后 | `ddfce68` | 尚未创建 | `main` |
| 分支提交后 | `ddfce68` | `61ae8eb` | `feature/training-data` |
| 快进合并后 | `61ae8eb` | `61ae8eb` | `main` |

```mermaid
flowchart TB
    subgraph before["合并前"]
        direction LR
        A["ddfce68<br/>分词器"] --> B["61ae8eb<br/>训练数据"]
        M["main"] -.-> A
        F["feature/training-data"] -.-> B
    end
    subgraph after["合并后"]
        direction LR
        C["ddfce68<br/>分词器"] --> D["61ae8eb<br/>训练数据"]
        N["HEAD → main"] -.-> D
        G["feature/training-data"] -.-> D
    end
    style A fill:#dbeafe,color:#111
    style D fill:#bbf7d0,color:#111
```

**为什么分支图仍是一条线？** 创建分支时两个名字可以指向同一个提交。开发期间 `main` 没有独立的新提交。快进合并只移动 `main` 的指向，原来的两个提交都保留，没有产生第三个提交。VS Code 的“源代码管理图”里可以看到两个分支标签落在同一个节点上。

### 6.2 从暂存到合并

以下命令按本次操作顺序整理，供回看。合并已经完成，无需重复创建分支或提交。

```bash
cd ~/Documents/LLM_study/MyLLM/MyTokenizer
git add training_data.py
git switch -c feature/training-data
git diff --staged --stat
git commit -m "feat: 实现滑动窗口训练数据构建与PyTorch张量转换"
```

在原位置创建分支时，已暂存的新版文件仍然保留。`git add` 成功后常常没有输出，可以看 `git status --short`。`??` 表示未跟踪，第一列的 `A` 表示新文件已暂存。

```bash
git switch main
git merge --ff-only feature/training-data
```

本次合并的关键输出如下。

```text
Updating ddfce68..61ae8eb
Fast-forward
 training_data.py | 312 +++++++++++++++++++++++++++++++++++++++++++++++++++++++
 1 file changed, 312 insertions(+)
```

### 6.3 只读检查版本

```bash
git status --short --branch
git log --oneline --decorate --all -2
git rev-list --left-right --count main...feature/training-data
```

```text
## main
61ae8eb (HEAD -> main, feature/training-data) feat: 实现滑动窗口训练数据构建与PyTorch张量转换
ddfce68 feat: 完成MyTokenizer字符级分词器
0    0
```

第一条命令只输出分支名，说明工作区干净。最后两个 0 表示两侧各自独有的提交数均为零。开发分支保留在本机。本次没有推送远程仓库，也没有新增或重跑自动化测试。

| 想查看的内容 | 使用的命令 |
|---|---|
| 未暂存的已跟踪修改 | `git diff` |
| 即将提交的修改 | `git diff --staged` |
| 两个版本的文件变化 | `git diff --stat ddfce68 61ae8eb` |
| 当前分支、指向和提交历史 | `git log --oneline --graph --decorate --all` |

**目录范围**　`MyLLM/.venv` 是 Python 环境，`MyLLM/MyTokenizer/.git` 是版本库。`MyLLM/Tensor` 是同级目录，里面的练习和这份笔记都不属于上述提交。停在 `MyLLM` 执行 Git 命令会找不到仓库，进入 `MyTokenizer` 即可。

## 7. 张量与训练数据

[张量练习](../MyLLM/Tensor/tensor_practice.py) · [滑动窗口与批量数据](../MyLLM/MyTokenizer/training_data.py)

**运行环境**　今天使用 `MyLLM/.venv` 中的 PyTorch 2.8.0。以下命令都从 `MyLLM` 运行。

```bash
cd ~/Documents/LLM_study/MyLLM
source .venv/bin/activate
python Tensor/tensor_practice.py
python MyTokenizer/training_data.py
```

初次运行曾出现 `No module named 'numpy'` 警告，张量计算和反向传播仍然成功。检查设备时用 `torch.cuda.is_available()` 或 `torch.backends.mps.is_available()`。省略括号只会得到函数对象。查看某个张量实际所在的设备用 `x.device`。

### 7.1 五个属性与常用操作

**问题**　看到一组数字时，怎样判断这个张量能否交给下一段计算？先读形状、维度数、元素数、类型和设备。

```python
import torch

x = torch.arange(1, 13).reshape(2, 2, 3)
print(tuple(x.shape), x.ndim, x.numel(), x.dtype, x.device)
# (2, 2, 3) 3 12 torch.int64 cpu
```

| 对象 | 示例 | 形状 | 元素数 |
|---|---|---|---:|
| 标量 | `torch.tensor(10)` | `()` | 1 |
| 向量 | `torch.tensor([1, 2, 3, 4, 5])` | `(5,)` | 5 |
| 矩阵 | `torch.arange(6).reshape(2, 3)` | `(2, 3)` | 6 |
| 三维张量 | 上方的 `x` | `(2, 2, 3)` | 12 |

`shape`、`ndim`、`dtype` 和 `device` 直接读取。`numel()` 需要调用。`item()` 取出单个元素的 Python 数值，`tolist()` 把张量转换成列表，方便交给 `decode()`。词元编号使用 `torch.long`，也就是 `torch.int64`。需要计算梯度的权重用浮点数。

### 7.2 向量化与归约

**问题**　如何一次算出三个样本的预测和损失？把输入放进张量，用同一组参数对全部位置运算，再用 `mean()` 得到平均损失。

```python
x = torch.tensor([5., 10., 15.])
target = torch.tensor([5., 10., 15.])
pred = 0.8 * x + 0.5
losses = 0.5 * (pred - target) ** 2
print(pred.tolist())             # [4.5, 8.5, 12.5]
print(losses.tolist())           # [0.125, 1.125, 3.125]
print(round(losses.mean().item(), 4))  # 1.4583
```

`a + b`、`a - b`、`a * b`、`a / b` 按位置运算。`sum()` 求和，`mean()` 求平均，`max()` 返回最大值，`argmax()` 返回最大值的下标。一维向量 `[1, 2, 3, 4]` 的最大值为 4，下标为 3。

### 7.3 索引、切片与形状变换

```python
a = torch.arange(1, 7).reshape(2, 3)
print(a.tolist())                   # [[1, 2, 3], [4, 5, 6]]
print(a[0].tolist())                # [1, 2, 3]
print(a[0:1].tolist())              # [[1, 2, 3]]
print(a[:, -1].tolist())            # [3, 6]
print(a.reshape(3, 2).tolist())     # [[1, 2], [3, 4], [5, 6]]
print(a.transpose(0, 1).tolist())   # [[1, 4], [2, 5], [3, 6]]
```

整数索引会移除对应维度，切片保留维度。`reshape` 按原来的逻辑顺序重新分组，转置交换两个轴。两者的形状可以一样，数字排列却不同。

下面各行都单独从 `z = torch.arange(24).reshape(2, 3, 4)` 出发。

| 操作 | 输出形状 | 用途 |
|---|---|---|
| `z.reshape(-1, 4)` | `(6, 4)` | 让框架推算一维，元素总数仍为 24 |
| `z.view(2, 12)` | `(2, 12)` | 共享底层存储，要求步幅与新形状兼容 |
| `z.flatten(1)` | `(2, 12)` | 保留第一维，合并其余维度 |
| `z.transpose(1, 2)` | `(2, 4, 3)` | 交换两个轴 |
| `z.permute(2, 0, 1)` | `(4, 2, 3)` | 指定所有轴的新顺序 |
| `z.unsqueeze(0)` | `(1, 2, 3, 4)` | 增加一个大小为 1 的维度 |
| `z.unsqueeze(0).squeeze(0)` | `(2, 3, 4)` | 只删除指定的单例维度 |
| `z.transpose(1, 2).contiguous()` | `(2, 4, 3)` | 保持逻辑顺序，按需连续存储 |

基本切片通常共享存储。修改 `a[0]` 得到的视图会影响 `a`。需要独立副本时使用 `a[0].clone()`。`reshape()` 可能返回视图，也可能复制数据。

### 7.4 广播与矩阵乘法

**问题**　为什么有时只想得到三个误差，程序却计算出九个？广播从右侧对齐各维，缺少的维度按 1 处理。对应大小相等或其中一个为 1 时就能运算。

```python
pred = torch.tensor([[8.5], [15.], [23.]])
target = torch.tensor([10., 16., 20.])
print((pred - target).shape)            # torch.Size([3, 3])
pred = pred.squeeze(1)
assert pred.shape == target.shape
print((pred - target).tolist())         # [-1.5, -1.0, 3.0]
```

**问题**　如何让多个特征共同影响一个输出？向量点积先逐项相乘再相加。矩阵乘法把左边每一行与右边每一列分别做点积。

```python
A = torch.tensor([[1, 2], [3, 4]])
B = torch.tensor([[5, 6], [7, 8]])
print((A * B).tolist())       # [[5, 12], [21, 32]]
print((A @ B).tolist())       # [[19, 22], [43, 50]]
print((A @ B + torch.tensor([1, 2])).tolist())
# [[20, 24], [44, 52]]
```

左上角的 19 来自 $1\times5+2\times7$。对二维矩阵，$(m,n)@(n,p)$ 得到 $(m,p)$。在线性计算 $Y=XW+b$ 中，矩阵乘法组合各个输入特征，广播把同一组偏置加到每一行。

### 7.5 从五句话构造十五个窗口

**问题**　五句话长度不同，怎样组成矩形张量？先按换行拆句，再逐句清洗与编码。每个窗口保留 9 个编号，分别切出 8 个输入和 8 个目标。窗口只在句内移动。

| 句子 | 清洗后长度 | 步长为 1 时的窗口数 |
|---|---:|---:|
| 我喜欢学习人工智能 | 9 | 1 |
| 我喜欢学习深度学习 | 9 | 1 |
| 人工智能正在改变世界 | 10 | 2 |
| 深度学习是人工智能的一部分 | 13 | 5 |
| 我希望能够独立构建大语言模型 | 14 | 6 |
| 合计 | 55 | 15 |

长度为 $N$，窗口宽度为 $W$，步长为 1，可用窗口数为 $\max(0,N-W+1)$。窗口重叠会重复使用原始字符。

**A · 截取窗口。** 这段接在 `training_data.py` 已经得到 `encoded_sentences` 的位置。

```python
block_size = 8
window_size = block_size + 1
windows = []
for ids in encoded_sentences:
    for start in range(len(ids) - window_size + 1):
        windows.append(ids[start:start + window_size])
print(len(windows))  # 15
```

**B · 生成输入和目标。** 第一个冒号保留全部样本，第二个轴负责错开文字。

```python
all_tokens = torch.tensor(windows, dtype=torch.long)
X_batch = all_tokens[:, :-1]
Y_batch = all_tokens[:, 1:]
print(all_tokens.shape, X_batch.shape, Y_batch.shape)
print(tokenizer.decode(X_batch[0].tolist()))
print(tokenizer.decode(Y_batch[0].tolist()))
```

```text
torch.Size([15, 9]) torch.Size([15, 8]) torch.Size([15, 8])
我喜欢学习人工智
喜欢学习人工智能
```

**两次“去掉我”的原因不同。** 同一窗口中，目标从“喜”开始，因为它是“我”的下一个字。滑到下一个窗口时，移除最左边的字是为了维持固定宽度。第一句话正好 9 个字，只有一个窗口，“我”始终保留在这条输入里。

```mermaid
flowchart TD
    A["5 句话，55 个字"] --> B["逐句编码，窗口宽 9，步长 1"]
    B --> C["15 × 9 个编号"]
    C --> D["输入 X，15 × 8"]
    C --> E["目标 Y，15 × 8"]
    D --> F["第一个位置看到 我"]
    E --> G["第一个位置的答案 喜"]
    F --> H["共 120 个预测位置，含重叠"]
    G --> H
    style D fill:#dbeafe,color:#111
    style E fill:#fef3c7,color:#111
```

`training_data.py` 实际完成了数据准备、解码和检查。15 个窗口共存储 135 个编号，形成 120 个预测位置。这里没有更新模型参数，也不能把重叠窗口当成 120 个独立样本。

## 8. 自动求导与梯度清零

[自动求导实验源码](../MyLLM/Tensor/autograd_practice.py)

**问题**　怎样确认程序计算的梯度正确？

**做法**　先用一个能算出答案的例子，再用 `backward()` 对照。沿用 [第一天运算符练习](../MyLLM/operators.py) 中同时更新权重与偏置的版本。

$$
\hat y=wx+b,\quad e=\hat y-y,\quad L=\frac{1}{2}e^2
$$

由幂法则和链式法则，$\partial L/\partial w=ex$，$\partial L/\partial b=e$。取 $x=10$、$w=0.8$、$b=0.5$、目标 $y=10$，得到 $\hat y=8.5$、$e=-1.5$、$L=1.125$。

```mermaid
flowchart LR
    A["x, w, b"] --> B["前向得到预测 8.5"]
    B --> C["误差 -1.5"]
    C --> D["损失 1.125"]
    D --> E["backward 沿图回传"]
    E --> F["权重梯度 -15"]
    E --> G["偏置梯度 -1.5"]
    style D fill:#fef3c7,color:#111
    style E fill:#ede9fe,color:#111
    style F fill:#bbf7d0,color:#111
    style G fill:#bbf7d0,color:#111
```

### 8.1 对照手算

```python
import torch

w = torch.tensor(0.8, requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)
loss = 0.5 * (w * 10 + b - 10) ** 2
loss.backward()
print(loss.item(), w.grad.item(), b.grad.item())
print("梯度绝对误差", abs(w.grad.item() + 15), abs(b.grad.item() + 1.5))
```

```text
1.125 -15.0 -1.5
梯度绝对误差 0.0 0.0
```

`backward()` 计算并累积梯度，更新参数还需要单独执行。

### 8.2 有意漏掉一次清零

接着上一段，不修改参数。每次都重新计算损失，建立新的计算图。

```python
loss = 0.5 * (w * 10 + b - 10) ** 2
loss.backward()
print("未清零", w.grad.item(), b.grad.item())

w.grad = None
b.grad = None
loss = 0.5 * (w * 10 + b - 10) ** 2
loss.backward()
print("清零后", w.grad.item(), b.grad.item())
```

```text
未清零 -30.0 -3.0
清零后 -15.0 -1.5
```

### 8.3 什么时候清零，什么时候累积

![同一样本反向传播两次，权重梯度从负十五累加到负三十](figures/accumulation.png)

图中起点和清零后的 0 表示没有历史梯度贡献。代码中把 `.grad` 设为 `None` 后直接打印会看到 `None`。参数 `w`、`b` 仍是原值。重新做前向计算会构建新的计算图，同一组参数上的 `.grad` 却会一直保留到显式清除。

| 训练目的 | 清除梯度 | 反向传播 | 更新参数 |
|---|---|---|---|
| 每个小批量独立更新 | 每批开始时 | 每批一次 | 每批一次 |
| 把 4 个等大小的小批量当作一组 | 每组开始时 | 每批的平均损失除以 4，再各反传一次 | 第 4 批结束后一次 |

第 2 行的除以 4 是为了得到整组的平均梯度。若每批有效样本数不同，应按各批的有效样本数加权。

![同一条样本使用一次梯度与累加两次梯度的损失对比](figures/loss_curve.png)

**读图方法**　横轴是预测值，纵轴是损失。起点在 8.5，最低点在 10。固定学习率 0.01，只用一次梯度更新，预测值到 10.015，损失约 0.0001125。重复同一份梯度两次直接相加后才更新一次，预测值到 11.53，损失约 1.17045，比起点 1.125 还高。两种情况都只执行了一次参数更新。

## 9. 线性回归与交叉熵

[线性回归源码](../MyLLM/Tensor/linear_regression.py) · [交叉熵源码](../MyLLM/Tensor/cross_entropy_practice.py)

| 任务 | 模型给出什么 | 正确答案 | 损失衡量什么 |
|---|---|---|---|
| 线性回归 | 一个数，例如 8.5 | 目标数值 10 | 预测相差多少 |
| 预测下一个字 | 每个候选字的分数 | “欢”的编号 2 | 正确字分到了多少概率 |

### 9.1 从梯度到参数更新

**问题**　梯度算出来后，参数怎样变好？这里用最简单的随机梯度下降（SGD）。每个参数沿着自己的梯度反方向走一小步，步长受学习率 $\eta$ 控制。

$$
w_{\text{新}}=w-\eta\,ex,\qquad b_{\text{新}}=b-\eta\,e
$$

代入第 8 节的梯度，$w_{\text{新}}=0.8-0.01\times(-15)=0.95$，$b_{\text{新}}=0.5-0.01\times(-1.5)=0.515$。两处梯度均为负数，所以更新后两个参数都变大。把新参数放回公式，$0.95\times10+0.515=10.015$。

**A · 设置起点。** 参数在循环外创建一次。优化器持有这两个张量，负责用梯度修改它们。

```python
import torch

w = torch.tensor(0.8, requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)
optimizer = torch.optim.SGD([w, b], lr=0.01)
history = []
```

**B · 记录损失，判断停止，再更新。** 接上段运行。这里把原文件中的 `weight` 和 `bias` 简写成 `w` 和 `b`。

```python
for step in range(201):
    optimizer.zero_grad()
    prediction = w * 10 + b
    loss = 0.5 * (prediction - 10) ** 2
    history.append(loss.item())
    print(step, round(prediction.item(), 6), f"{loss.item():.6g}")
    if loss.item() < 1e-7 or step == 200:
        break
    loss.backward()
    optimizer.step()
```

输出的三列依次是已更新次数、预测值、损失。

```text
0 8.5 1.125
1 10.015 0.000112505
2 9.999849 1.13523e-08
```

| 已更新次数 | 权重约值 | 偏置约值 | 发生的事情 |
|---:|---:|---:|---|
| 0 | 0.8000 | 0.50000 | 记录初始损失，反传并更新 |
| 1 | 0.9500 | 0.51500 | 损失仍高于目标，再更新一次 |
| 2 | 0.9485 | 0.51485 | 损失低于目标，直接停止 |

**两次更新，三条损失。** 第 0 条记录属于初始参数。每次更新后都要重新做前向计算，才能知道上一步的效果。这里 `len(history) - 1` 正好是更新次数。一个样本只能约束 $10w+b$ 的值，多组参数都能拟合它，不能据此判断模型对新输入的表现。

```mermaid
flowchart TD
    A["初始化参数一次"] --> B["清除旧梯度"]
    B --> C["用当前参数做预测"]
    C --> D["计算并记录损失"]
    D --> E{"达到目标或更新上限？"}
    E -->|是| F["停止，保留当前参数"]
    E -->|否| G["loss.backward 计算并累加梯度"]
    G --> H["optimizer.step 更新参数"]
    H --> B
    style F fill:#bbf7d0,color:#111
    style H fill:#dbeafe,color:#111
```

### 9.2 学习率与损失曲线

这是课堂对照示例。原文件 `linear_regression.py` 采用 0.01。其余三组用同样的初值、样本、停止阈值和最多 200 次更新作比较。

![四种学习率在相同起点的损失变化，图中仅展示前六次更新](figures/learning_rates.png)

| 学习率 | 更新次数 | 最后损失约值 | 停止原因 |
|---:|---:|---:|---|
| 0.001 | 77 | 8.53 × 10⁻⁸ | 达到目标 |
| 0.005 | 12 | 5.26 × 10⁻⁸ | 达到目标 |
| 0.01 | 2 | 1.14 × 10⁻⁸ | 达到目标 |
| 0.02 | 200 | 3,098.94 | 达到更新上限，损失持续上升 |

**为什么 0.02 会失败？** 把本节的两个参数更新公式放回 $e=wx+b-y$，就得到

$$
e_{\text{新}}=(1-\eta(x^2+1))e=(1-101\eta)e.
$$

学习率 0.01 时，误差乘以 −0.01，方向翻转、大小缩到原来的百分之一。学习率 0.02 时，误差乘以 −1.02，方向翻转、大小却增加了 2%。本例只要 $0<\eta<2/101$ 就会逐步缩小非零误差。这个范围依赖输入、损失定义和参数更新方式。

### 9.3 把正确答案的概率变成损失

**问题**　“我、喜、欢”分别编号为 0、1、2。编号只标识类别，相邻的编号没有远近含义。预测下一个字时，先给每个候选字打分，再看正确答案分到了多少概率。

**A · 看三个候选字。** 这里使用独立的三字小词表，正确答案是“欢”。最高分 3 给了“喜”。

```python
import torch
import torch.nn.functional as F

vocab = ["我", "喜", "欢"]
target = torch.tensor([2], dtype=torch.long)
logits = torch.tensor([[1., 3., 2.]], requires_grad=True)
p = logits.softmax(dim=-1)
print(vocab[logits.argmax(dim=-1).item()], vocab[target.item()])
print([f"{value:.2%}" for value in p[0].tolist()])
# 喜 欢
# ['9.00%', '66.52%', '24.47%']
```

**B · 取出正确答案的概率。** 单个位置的交叉熵为 $L=-\ln(p_{\text{正确}})$。这里取的是“欢”的 24.47%。正确答案的概率越接近 1，损失越接近 0。

```python
manual = -torch.log(p[0, target.item()])
loss = F.cross_entropy(logits, target)
print(f"{manual.item():.6f}", f"{loss.item():.6f}")
print(f"{abs(manual.item() - loss.item()):.2e}")
# 1.407606 1.407606
# 1.19e-07
```

两条计算路径的微小差异来自浮点精度。查看概率可用 `softmax`，调用 `F.cross_entropy` 直接传入原始分数 `logits`。函数内部已经包含把分数转换成对数概率的计算。

**C · 只提高“欢”的分数。** 这一步手动改动了分数，目的是单独观察损失如何变化。

```python
new_logits = torch.tensor([[1., 3., 4.]])
new_p = new_logits.softmax(dim=-1)
new_loss = F.cross_entropy(new_logits, target)
print(f"{new_p[0, 2].item():.2%}", f"{new_loss.item():.6f}")
# 70.54% 0.349012
```

**D · 回到原始分数计算梯度。** 正确答案“欢”用向量 `[0, 0, 1]` 表示。单个位置的分数梯度等于预测概率减去这个向量。

```python
loss.backward()
print([round(g, 4) for g in logits.grad[0].tolist()])
# [0.09, 0.6652, -0.7553]
```

如果直接对这三个分数做一次梯度下降，前两个会降低，第三个会提高。这个文件演示了对分数求导。要更新产生这些分数的权重，需要分数与权重之间有计算图，并调用优化器的 `step()`。

### 9.4 把滑动窗口与交叉熵连起来

**拿第一句话对照。** 输入第一个位置是“我”，答案是“喜”。输入前两个位置是“我喜”，第二个位置的答案是“欢”。计算某个位置的预测时只能用到该位置及以前的输入，避免提前读到答案。

| 张量 | 形状 | 一行或一个位置的含义 |
|---|---|---|
| `X_batch` | `[15, 8]` | 每个窗口提供 8 个输入编号 |
| `Y_batch` | `[15, 8]` | 同一行的每个答案都向后错开一个字 |
| 假设模型输出的分数 | `[15, 8, 35]` | 每个位置都有 35 个候选分数 |
| 展平后的分数和答案 | `[120, 35]` 和 `[120]` | 第 $i$ 行分数与第 $i$ 个答案一一对应 |

下面用全零分数演示形状如何对齐。示例承接第 7.5 节的 `Y_batch` 和分词器。35 个候选字或特殊词元得分一致，每个正确答案的概率都是 $1/35$。平均交叉熵应为 $\ln 35\approx3.5553$。

```python
import torch.nn.functional as F

vocab_size = tokenizer.vocab_size()
scores = torch.zeros(*Y_batch.shape, vocab_size)
flat_scores = scores.reshape(-1, vocab_size)
flat_targets = Y_batch.reshape(-1)
print(flat_scores.shape, flat_targets.shape)
print(round(F.cross_entropy(flat_scores, flat_targets).item(), 4))
# torch.Size([120, 35]) torch.Size([120])
# 3.5553
```

**样本数、预测位置数与更新次数是三个量。** 15 个窗口共有 120 个预测位置。假设一次取 3 个窗口，每批包含 24 个预测位置，每批更新一次，那么完整看一遍数据（1 个 epoch）更新 5 次，10 遍更新 50 次。这里的次数是说明批量如何影响更新次数的例子。

```mermaid
flowchart TD
    A["窗口中的 9 个编号"] --> B["前 8 个编号作为输入 X"]
    A --> C["后 8 个编号作为答案 Y"]
    B --> D["用当前参数为各个位置打分"]
    D --> E["交叉熵衡量每个答案的概率"]
    C --> E
    E --> F["平均损失"]
    F --> G["反向传播，得到参数梯度"]
    G --> H["优化器更新参数"]
    H --> D
    style C fill:#fef3c7,color:#111
    style H fill:#bbf7d0,color:#111
```

**今天实际完成的范围**　分词器项目产出 `X_batch` 和 `Y_batch`。线性回归实验真正更新了权重和偏置。交叉熵实验使用手工给出的分数。上图把这三部分的关系放在一起，当前项目还没有用这 15 个窗口训练语言模型。

## 10. 复习速查

[返回第 1–2 天复习目录](../第1-2天复习目录.md)

| 复习用时 | 对照内容 | 记住的结果 |
|---|---|---|
| 2 分钟 | 第 6 节的分支图 | 同一个提交可以同时有两个分支名 |
| 3 分钟 | 第 7.5 节的第一行输入与目标 | 窗口宽 9，输入和目标各宽 8，按位置预测下一个字 |
| 2 分钟 | 第 8 节的梯度图 | 重复反传会累加梯度，清除梯度保留参数 |
| 3 分钟 | 第 9 节的两组损失 | 回归关注数值偏差，交叉熵关注正确类别的概率 |

### 配套资料

- [李沐 · 数据操作](https://zh.d2l.ai/chapter_preliminaries/ndarray.html) · 先看索引、切片和广播。
- [李沐 · 线性代数](https://zh.d2l.ai/chapter_preliminaries/linear-algebra.html) · 手算一次矩阵乘法的第一行。
- [李沐 · 自动微分](https://zh.d2l.ai/chapter_preliminaries/autograd.html) · 对照梯度累积实验。
- [李沐 · 语言模型](https://zh.d2l.ai/chapter_recurrent-neural-networks/language-model.html) · 回看序列划分与错位标签。
- [Karpathy · Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) · 在 micrograd 部分跟随一个标量从前向计算到反向求导。
