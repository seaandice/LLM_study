# LLM_study

从零练习语言模型。先把中文文本转换成数字，再用 Bigram 学习下一个字，最后用两层 MiniGPT 把中文算式转换成结构化指令。

## 学习入口

| 内容 | 文件 |
| --- | --- |
| Python 基础、梯度下降 | [第一天笔记](day_first/first_day.md) · [练习](MyLLM/) |
| 字符级分词、张量与自动求导 | [第二天笔记](day_second/second_day.md) · [张量练习](MyLLM/Tensor/) |
| 数据集、Bigram 训练和重载 | [第三天笔记](day_third/third_day.md) · [源码](MyLLM/MyTokenizer/) · [实验结果](day_third/day3_results.json) |
| 中文算式与结构化输出 | [MiniGPT 源码](MiniGPT/) · [问答与计算器实验手册](MiniGPT-问答与计算器实验手册.md) |
| 复习与进度 | [复习目录](第1-2天复习目录.md) · [自测](第1-2天自测.html) · [11 天打卡页](MiniGPT-NVIDIA-15天学习打卡.html) |

下载或克隆仓库后，用浏览器打开 HTML 文件。打卡页沿用旧文件名，当前计划共 11 天。打卡记录保存在浏览器本地。指向同级「论文合集」目录的链接需要本地资料。

## 本地运行

在仓库根目录打开终端。下列命令适用于 macOS，使用 Python 3.9 和 CPU 即可运行示例。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r MiniGPT/requirements.txt
```

### 训练一个字符级 Bigram

```bash
cd MyLLM/MyTokenizer
python -m unittest -q test_tokenizer test_dataset test_dataloader
python train_loop.py
```

看到输入提示后，可以输入「我喜欢」观察续写。输入「退出」结束交互，脚本会计算验证损失并保存模型。接着在同一目录执行以下命令。

```bash
python load_bigram.py
cd ../..
```

重载脚本会检查保存前后的预测结果，并写入 `outputs/bigram/day3_results.json`。第三天笔记链接到 [day_third](day_third/) 中留存的示例，方便和重新训练的结果对照。

### 训练 MiniGPT

在仓库根目录执行以下命令。训练脚本先学习整段序列，再集中学习回答，最后统计整条回答的匹配数。

```bash
python MiniGPT/train.py
```

例如，输入「请算2加3」对应的目标格式为 `{"op":"+","a":2,"b":3}`。训练数据使用两项一位数和加、减、乘三种运算。实验手册中的概念问答和实时智能体属于学习计划。

完成训练后，可选做新句式的 LoRA 实验。

```bash
python MiniGPT/adapt.py
```

权重在本地生成，分别存放于 `MyLLM/MyTokenizer/outputs/bigram/` 和 `MiniGPT/runs/`。虚拟环境、密钥、训练目录与个人备份不随仓库分发。
