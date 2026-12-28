# ============================================
# MyTokenizer 程序运行入口
# ============================================

from pathlib import Path

# 导入数据处理流程
from pipeline import load_or_build


# ============================================
# 定义主函数
# ============================================

def main():

    # 获取当前文件所在目录
    folder = Path(__file__).resolve().parent

    # 设置训练数据路径
    data_path = folder / "data.txt"

    # 设置词表文件路径
    vocab_path = folder / "vocab.json"

    # 自动加载或构建分词器
    tokenizer, status = load_or_build(
        data_path,
        vocab_path
    )

    # 输出运行状态
    print("\n========== 分词器初始化 ==========")

    print("运行状态:", status)

    print("词表大小:", tokenizer.vocab_size())

    print("字符总数:", tokenizer.total_chars)

    print("不同字符数量:", len(tokenizer.char_count))


    # ========================================
    # 准备测试文本
    # ========================================

    test_texts = [
        "我喜欢人工智能",
        "我喜欢编程",
        "我我我",
        ""
    ]


    # ========================================
    # 执行编码和解码测试
    # ========================================

    print("\n========== 编码与解码测试 ==========")

    for text in test_texts:

        # 编码
        ids = tokenizer.encode(text)

        # 解码
        decoded = tokenizer.decode(ids)

        # 输出结果
        print("原始文字:", repr(text))

        print("编码结果:", ids)

        print("解码结果:", repr(decoded))

        print("是否成功还原:", text == decoded)

        print("-" * 30)


# ============================================
# 程序入口
# ============================================

if __name__ == "__main__":

    main()