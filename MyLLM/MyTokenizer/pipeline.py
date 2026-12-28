# ============================================
# MyTokenizer 数据处理流程模块
# ============================================

from pathlib import Path

# 导入文本处理模块
from text_processing import read_text, clean_text

# 导入支持JSON保存和加载的分词器
from tokenizer_json import JsonTokenizer


# ============================================
# 自动加载或构建分词器
# ============================================

def load_or_build(data_path, vocab_path):

    # 将词表路径转换为Path对象
    vocab_path = Path(vocab_path)

    # 创建分词器对象
    tokenizer = JsonTokenizer()

    # 判断是否已经存在词表文件
    if vocab_path.exists():

        # 加载已有词表
        tokenizer.load_vocab(vocab_path)

        # 返回分词器对象和运行状态
        return tokenizer, "加载已有词表"

    # ========================================
    # 如果词表不存在，则重新构建
    # ========================================

    # 读取训练文本
    original_text = read_text(data_path)

    # 清洗训练文本
    text = clean_text(original_text)

    # 检查训练数据是否为空
    if not text:
        raise ValueError("清洗后没有可用于建词表的字符")

    # 构建词表
    tokenizer.build_vocab(text)

    # 保存词表
    tokenizer.save_vocab(vocab_path)

    # 返回分词器对象和运行状态
    return tokenizer, "新建并保存词表"