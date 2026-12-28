"""第一课：将自然语言和工具调用变成下一字预测任务。"""
import json
import random
import torch

# 同一行里的表达含义相同。最后一个模板留给迁移实验。
WORDS = {
    "+": ("{a}加{b}", "{a}加上{b}", "{a}与{b}的和", "求{a}和{b}的和", "把{a}加上{b}"),
    "-": ("{a}减{b}", "{a}减去{b}", "{a}与{b}的差", "求{a}和{b}的差", "把{a}减去{b}"),
    "*": ("{a}乘{b}", "{a}乘以{b}", "{a}与{b}的积", "求{a}和{b}的积", "把{a}乘以{b}"),
}
PREFIXES = ("", "请算", "帮我算", "计算", "请计算")
PAD, BOS, SEP, EOS, UNK = range(5)
SPECIAL = ["<填充>", "<开始>", "<回答>", "<结束>", "<未知>"]


def build():
    # 先按数字对分组，再生成句式。这样同一对数不会泄漏到训练和测试两边。
    pairs = [(i, j) for i in range(10) for j in range(10)]
    random.Random(42).shuffle(pairs)
    groups = {key: [] for key in ("train", "valid", "test", "new_train", "new_test")}
    for i, (a, b) in enumerate(pairs):
        split = "train" if i < 75 else ("valid" if i < 85 else "test")
        for op, phrases in WORDS.items():
            target = json.dumps({"op": op, "a": a, "b": b}, separators=(",", ":"))
            for phrase in phrases[:-1]:
                q = phrase.format(a=a, b=b)
                for prefix in PREFIXES:
                    groups[split].append((prefix + q, target))
            if split != "valid":
                q = phrases[-1].format(a=a, b=b)
                groups["new_" + split].append((q, target))
    return groups


DATA = build()
# 词表由任务允许的字符组成。为后面的新句式预留“把”。
VOCAB = SPECIAL + sorted(set("把" + "".join(q + a for q, a in DATA["train"])))
INDEX = {c: i for i, c in enumerate(VOCAB)}


def encode(text):
    return [INDEX.get(c, UNK) for c in text]


def prompt(text):
    return [BOS] + encode(text) + [SEP]


def batches(rows):
    """一次准备好所有样本。标签右移一位，-100 表示此位置不计分。"""
    width = max(len(prompt(q)) + len(encode(a)) for q, a in rows)
    x = torch.full((len(rows), width), PAD, dtype=torch.long)
    all_y = torch.full_like(x, -100)
    answer_y = torch.full_like(x, -100)
    for i, (q, a) in enumerate(rows):
        prefix = prompt(q)
        seq = torch.tensor(prefix + encode(a) + [EOS])
        n = len(seq) - 1
        x[i, :n] = seq[:-1]
        all_y[i, :n] = seq[1:]
        start = len(prefix) - 1
        answer_y[i, start:n] = seq[start + 1:]
    return x, all_y, answer_y


if __name__ == "__main__":
    q, a = DATA["train"][0]
    print("问题", q, "目标", a)
    print("词表", VOCAB)
    print("输入字 / 下一字 / 是否计入回答损失")
    x, y, labels = batches([(q, a)])
    for i, j, k in zip(x[0], y[0], labels[0]):
        print(VOCAB[i], "→", VOCAB[j], "✓" if k != -100 else "·")
