import json
from pathlib import Path

import torch

from bigram import BigramLanguageModel

from tokenizer_json import JsonTokenizer

folder = Path(__file__).resolve().parent / "outputs" / "bigram"

tokenizer = JsonTokenizer()

tokenizer.load_vocab(folder / "vocab.json")

data = torch.load(
    folder / "model.pt",
    map_location="cpu",
    weights_only=True
)

# 检查词表编号是否一致
if tokenizer.id_to_char != data["id_to_char"]:
    raise ValueError("词表编号不匹配")

# 创建模型结构
model = BigramLanguageModel(
    tokenizer.vocab_size()
)

# 加载训练好的参数
model.load_state_dict(data["weights"])

# 开启评估模式
model.eval()

# 获取保存前使用的测试文字
test_x = torch.tensor(
    [tokenizer.encode(data["text"])],
    dtype=torch.long
)

# 重新进行预测
with torch.no_grad():

    scores_after = model(test_x)

# 检查两次预测结果是否完全一致
if not torch.equal(scores_after, data["scores"]):
    raise ValueError("重载前后分数不一致")

print("重载检查通过，原始分数完全一致")

print(f"保存时的验证损失 {data['val_loss']:.6f}")


# 模块六：Bigram 只需要最后一个字，输入形状为 [1, 1]
def next_token(ids, sample=False):
    tokens = torch.tensor([[ids[-1]]], dtype=torch.long)
    scores = model(tokens)[0, -1]

    if sample:
        probs = torch.softmax(scores, dim=-1)
        return torch.multinomial(probs, 1).item()

    return torch.argmax(scores).item()


# 模块七：每次选一个新字，把它追加到原来的编号列表
def generate(prompt, num_new_tokens, sample=False):
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ValueError("请至少输入一个字")

    with torch.no_grad():
        for _ in range(num_new_tokens):
            next_id = next_token(ids, sample)
            ids.append(next_id)

    return tokenizer.decode(ids)


# 模块八：固定开头和随机种子，记录同一个模型的两种续写
if __name__ == "__main__":
    torch.manual_seed(42)
    prompt = "我"
    report = {
        "开头": prompt,
        "贪心续写": generate(prompt, 12),
        "随机续写": generate(prompt, 12, sample=True),
        "测试文字": data["text"],
        "重载前分数": data["scores"].tolist(),
        "重载后分数": scores_after.tolist(),
        "验证损失": data["val_loss"],
    }

    # 模块九：把张量转换成的列表和续写结果写到模型旁边
    path = folder / "day3_results.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("贪心续写 >", report["贪心续写"])
    print("随机续写 >", report["随机续写"])
    print("实验结果已保存到", path)
