# ========================================
# 模块一：导入需要的模块
# ========================================

from pathlib import Path

import torch
from torch.utils.data import Dataset

from tokenizer_json import JsonTokenizer
from text_processing import read_text


# ========================================
# 模块二：加载训练词表与训练数据
# ========================================

def load_data():
    folder = Path(__file__).resolve().parent

    # 两个数据集共用只从训练集构建的词表
    tokenizer = JsonTokenizer()
    tokenizer.load_vocab(folder / "train_vocab.json")

    train_documents = read_text(folder / "train.txt").splitlines()
    val_documents = read_text(folder / "val.txt").splitlines()

    return tokenizer, train_documents, val_documents


# ========================================
# 模块三：创建 Dataset 类
# ========================================

class LanguageModelDataset(Dataset):

    def __init__(self, documents, tokenizer, block_size):
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size 必须是正整数")

        self.documents = documents
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.windows = self._build_windows()

    # 3.2 每次滑动一个位置，每篇文档单独切窗
    def _build_windows(self):
        # 多取一个词元，用作最后一个位置的预测目标
        window_size = self.block_size + 1
        windows = []

        for document in self.documents:
            ids = self.tokenizer.encode(document)

            # 文档比窗口短时，循环会自动跳过这篇文档
            for start in range(len(ids) - window_size + 1):
                end = start + window_size
                windows.append(ids[start:end])

        return windows

    # 3.3 len(dataset) 返回可以取出的样本总数
    def __len__(self):
        return len(self.windows)

    # 3.4 和 3.5 dataset[index] 返回一对错开一位的张量
    def __getitem__(self, index):
        window = self.windows[index]
        x = torch.tensor(window[:-1], dtype=torch.long)
        y = torch.tensor(window[1:], dtype=torch.long)
        return x, y


# ========================================
# 模块四：创建训练集和验证集
# ========================================

# 直接运行本文件时展示样本，导入这个类时不读取文件或打印
if __name__ == "__main__":
    tokenizer, train_documents, val_documents = load_data()
    block_size = 4

    train_dataset = LanguageModelDataset(train_documents, tokenizer, block_size)
    val_dataset = LanguageModelDataset(val_documents, tokenizer, block_size)

    print("词表大小:", tokenizer.vocab_size())
    print("训练集文档数量:", len(train_documents))
    print("验证集文档数量:", len(val_documents))
    print("输入序列长度:", block_size)
    print("训练窗口总数量:", len(train_dataset))
    print("验证窗口总数量:", len(val_dataset))

    # ========================================
    # 模块五：检查前五个窗口和第一对输入、目标
    # ========================================

    print("\n========== 训练集滑动窗口 ==========")
    for index, window in enumerate(train_dataset.windows[:5]):
        print("窗口编号:", index)
        print("Token ID:", window)
        print("对应文字:", tokenizer.decode(window))
        print("窗口长度:", len(window))

    if len(train_dataset) > 0:
        x, y = train_dataset[0]
        print("\n========== 第一个训练样本 ==========")
        print("输入 X:", x, tokenizer.decode(x.tolist()))
        print("目标 Y:", y, tokenizer.decode(y.tolist()))
    else:
        print("没有足够长的训练文档，请减小 block_size 或补充语料。")
