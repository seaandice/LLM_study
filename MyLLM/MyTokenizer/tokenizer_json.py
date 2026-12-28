# ============================================
# MyTokenizer 第八阶段
# JSON序列化与反序列化
# ============================================

import json
from pathlib import Path

# 导入第七阶段编写的分词器
from tokenizer import MyTokenizer


# ============================================
# 任务8.1：继承原来的分词器
# ============================================

class JsonTokenizer(MyTokenizer):

    # ========================================
    # 任务8.2：保存词表
    # ========================================

    def save_vocab(self, path):

        # 检查是否已经构建词表
        if not self.vocab:
            raise ValueError("请先构建词表")

        # 将词表保存为JSON文件
        with open(path, "w", encoding="utf-8") as file:

            json.dump(
                self.vocab,
                file,
                ensure_ascii=False,
                indent=2
            )


    # ========================================
    # 任务8.3：加载词表
    # ========================================

    def load_vocab(self, path):

        # 从JSON文件中读取词表
        with open(path, "r", encoding="utf-8") as file:

            vocab = json.load(file)

        # 检查词表格式及特殊词元
        if not isinstance(vocab, dict) or "<UNK>" not in vocab:
            raise ValueError("词表格式错误或缺少 <UNK>")

        # 创建临时字典
        id_to_char = {}
        counts = {}
        probabilities = {}

        # 遍历加载的词表
        for char, info in vocab.items():

            # 获取字符编号
            token_id = info["id"]

            # 检查编号的数据类型和范围
            if type(token_id) is not int or not 0 <= token_id < len(vocab):

                raise ValueError(f"编号无效：{token_id}")

            # 检查编号是否重复
            if token_id in id_to_char:

                raise ValueError(f"编号重复：{token_id}")

            # 恢复反向词表
            id_to_char[token_id] = char

            # 恢复字符出现次数和概率
            if char != "<UNK>":

                counts[char] = info["count"]

                probabilities[char] = info["probability"]

        # 恢复字符总数量
        total = sum(counts.values())

        # 将加载的数据保存到当前对象
        self.vocab = vocab

        self.id_to_char = id_to_char

        self.char_count = counts

        self.char_probabilities = probabilities

        self.total_chars = total


# ============================================
# 任务8.4：主程序入口
# ============================================

if __name__ == "__main__":

    # 获取当前文件所在目录
    folder = Path(__file__).resolve().parent

    # 设置JSON文件保存路径
    path = folder / "vocab.json"


    # ========================================
    # 如果词表文件不存在，首次构建并保存
    # ========================================

    if not path.exists():

        # 读取训练文本
        text = (folder / "data.txt").read_text(
            encoding="utf-8"
        )

        # 清洗训练文本
        clean_text = text.strip().replace("。", "").replace("\n", "")

        # 创建分词器对象
        original = JsonTokenizer()

        # 构建词表
        original.build_vocab(clean_text)

        # 保存词表
        original.save_vocab(path)

        print("已保存词表", path)


    # ========================================
    # 创建一个全新的分词器对象
    # ========================================

    tokenizer = JsonTokenizer()

    # 从JSON文件中加载词表
    tokenizer.load_vocab(path)

    # 输出加载结果
    print("已加载词表，大小为", tokenizer.vocab_size())

    print("字符总数", tokenizer.total_chars)


    # ========================================
    # 任务8.5：验证加载后的编码和解码
    # ========================================

    for text in [
        "我喜欢人工智能",
        "我喜欢编程",
        "我我我",
        ""
    ]:

        # 使用加载后的词表编码
        ids = tokenizer.encode(text)

        # 输出编码和解码结果
        print(
            repr(text),
            "→",
            ids,
            "→",
            repr(tokenizer.decode(ids))
        )