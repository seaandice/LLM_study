# ============================================
# MyTokenizer 第七阶段
# 使用面向对象编程封装自己的字符级分词器
# ============================================

from pathlib import Path


# ============================================
# 任务7.1：定义分词器类
# ============================================

class MyTokenizer:

    # 初始化方法
    def __init__(self):

        # 保存字符出现次数
        self.char_count = {}

        # 保存字符出现概率
        self.char_probabilities = {}

        # 保存正向词表
        self.vocab = {}

        # 保存反向词表
        self.id_to_char = {}

        # 保存字符总数量
        self.total_chars = 0


    # ========================================
    # 任务7.2：自动构建词表
    # ========================================

    def build_vocab(self, text):

        # 清空原来的数据，避免重复构建时重复统计
        self.char_count = {}
        self.char_probabilities = {}
        self.vocab = {}
        self.id_to_char = {}
        self.total_chars = 0

        # 第一步：统计每个字符的出现次数
        for char in text:

            self.char_count[char] = (
                self.char_count.get(char, 0) + 1
            )

        # 第二步：计算字符总数量
        self.total_chars = sum(self.char_count.values())

        # 第三步：计算每个字符的出现概率
        for char, count in self.char_count.items():

            probability = count / self.total_chars

            self.char_probabilities[char] = probability

        # 第四步：自动构建正向词表
        for index, (char, count) in enumerate(self.char_count.items()):

            self.vocab[char] = {
                "id": index,
                "count": count,
                "probability": self.char_probabilities[char]
            }

        # 第五步：添加未知词元
        self.vocab["<UNK>"] = {
            "id": len(self.vocab),
            "count": 0,
            "probability": 0.0
        }

        # 第六步：构建反向词表
        for char, info in self.vocab.items():

            token_id = info["id"]

            self.id_to_char[token_id] = char


    # ========================================
    # 任务7.3：实现编码器
    # ========================================

    def encode(self, text):

        # 判断是否已经构建词表
        if not self.vocab:
            raise ValueError("请先调用 build_vocab() 构建词表")

        # 创建空列表保存编码结果
        token_ids = []

        # 遍历输入文字
        for char in text:

            # 判断字符是否存在于词表中
            if char in self.vocab:

                token_id = self.vocab[char]["id"]

            else:

                token_id = self.vocab["<UNK>"]["id"]

            # 保存字符编号
            token_ids.append(token_id)

        # 返回完整数字序列
        return token_ids


    # ========================================
    # 任务7.3：实现解码器
    # ========================================

    def decode(self, token_ids):

        # 判断是否已经构建反向词表
        if not self.id_to_char:
            raise ValueError("请先调用 build_vocab() 构建词表")

        # 创建空列表保存字符
        chars = []

        # 遍历数字编号
        for token_id in token_ids:

            # 判断编号是否存在
            if token_id in self.id_to_char:

                char = self.id_to_char[token_id]

            else:

                char = "<UNK>"

            # 保存字符
            chars.append(char)

        # 将字符列表拼接为字符串
        return "".join(chars)


    # ========================================
    # 获取词表大小
    # ========================================

    def vocab_size(self):

        return len(self.vocab)


    # ========================================
    # 输出词表信息
    # ========================================

    def show_vocab(self):

        print("\n========== 完整词表 ==========")

        for char, info in self.vocab.items():

            print(
                f"字符: {char}, "
                f"编号: {info['id']}, "
                f"出现次数: {info['count']}, "
                f"出现概率: {info['probability']:.2%}"
            )

        print("字符总数量:", self.total_chars)

        print("不同字符数量:", len(self.char_count))

        print("词表总大小:", self.vocab_size())

        total_probability = sum(
            self.char_probabilities.values()
        )

        print(f"概率总和: {total_probability:.2%}")


# ============================================
# 主程序入口
# ============================================

if __name__ == "__main__":

    # 第一步：获取当前文件所在目录
    current_dir = Path(__file__).resolve().parent

    # 第二步：构建训练文本路径
    data_path = current_dir / "data.txt"

    # 第三步：读取训练文本
    with open(data_path, "r", encoding="utf-8") as file:

        text = file.read()

    # 第四步：文本清洗
    clean_text = text.strip()

    clean_text = clean_text.replace("。", "")

    clean_text = clean_text.replace("\n", "")

    print("========== 文本读取 ==========")

    print("原始文本:", text)

    print("清洗后的文本:", clean_text)

    print("原始字符数量:", len(text))

    print("清洗后字符数量:", len(clean_text))


    # ========================================
    # 创建分词器对象
    # ========================================

    tokenizer = MyTokenizer()

    # 构建词表
    tokenizer.build_vocab(clean_text)

    # 显示词表
    tokenizer.show_vocab()


    # ========================================
    # 测试一：正常文字编码与解码
    # ========================================

    print("\n========== 测试一 ==========")

    original_text = "我喜欢人工智能"

    # 编码
    encoded = tokenizer.encode(original_text)

    # 解码
    decoded = tokenizer.decode(encoded)

    print("原始文字:", original_text)

    print("编码结果:", encoded)

    print("解码结果:", decoded)

    print("是否成功还原:", original_text == decoded)


    # ========================================
    # 测试二：未知词元处理
    # ========================================

    print("\n========== 测试二 ==========")

    unknown_text = "我喜欢编程"

    encoded = tokenizer.encode(unknown_text)

    decoded = tokenizer.decode(encoded)

    print("原始文字:", unknown_text)

    print("编码结果:", encoded)

    print("解码结果:", decoded)

    print("是否成功还原:", unknown_text == decoded)


    # ========================================
    # 测试三：重复文字
    # ========================================

    print("\n========== 测试三 ==========")

    repeat_text = "我我我我我"

    encoded = tokenizer.encode(repeat_text)

    decoded = tokenizer.decode(encoded)

    print("原始文字:", repeat_text)

    print("编码结果:", encoded)

    print("解码结果:", decoded)


    # ========================================
    # 测试四：空字符串
    # ========================================

    print("\n========== 测试四 ==========")

    empty_text = ""

    encoded = tokenizer.encode(empty_text)

    decoded = tokenizer.decode(encoded)

    print("编码结果:", encoded)

    print("解码结果:", repr(decoded))


    # ========================================
    # 任务7.4：测试多个对象是否相互独立
    # ========================================

    print("\n========== 对象独立性测试 ==========")

    tokenizer1 = MyTokenizer()

    tokenizer2 = MyTokenizer()

    # 分别构建不同的词表
    tokenizer1.build_vocab("人工智能")

    tokenizer2.build_vocab("深度学习")

    print("分词器1的词表:", tokenizer1.vocab)

    print("分词器2的词表:", tokenizer2.vocab)

    print("分词器1编码结果:", tokenizer1.encode("人工"))

    print("分词器2编码结果:", tokenizer2.encode("人工"))

    # 验证两个对象是否使用不同的词表对象
    print("两个词表是否相互独立:",
          tokenizer1.vocab is not tokenizer2.vocab)