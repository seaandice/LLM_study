import torch
import torch.nn.functional as F

from bigram import BigramLanguageModel
from dataloader import create_dataloaders

tokenizer, train_loader, val_loader = create_dataloaders(
    block_size=4,
    batch_size=3,
    shuffle_train=False
)

vocab_size = tokenizer.vocab_size()

x, y = next(iter(train_loader))

print("词表大小:", vocab_size)
print("输入数据:", x)
print("正确答案:", y)

model = BigramLanguageModel(vocab_size)

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.5
)

def batch_loss(logits, targets):

    return F.cross_entropy(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1)
    )

# ========================================
# 模块八：检查模型训练效果
# ========================================

def show_result(step):

    with torch.no_grad():

        # 使用固定的第一批数据进行预测
        scores = model(x)

        # 计算损失
        loss = batch_loss(scores, y)

        # 获取正确答案
        target_id = y[0, 0].item()

        # 获取正确答案对应的概率
        prob = scores[0, 0].softmax(
            dim=-1
        )[target_id].item()

    print(
        f"第{step:3d}步 | "
        f"第一批损失 {loss.item():.6f} | "
        f"我→喜 {prob:.4%}"
    )

    # ========================================
# 模块九：封装单次训练
# ========================================

def train_one_batch(batch_x, batch_y):

    # 1. 梯度清零
    optimizer.zero_grad()

    # 2. 前向传播
    logits = model(batch_x)

    # 3. 计算损失
    loss = batch_loss(logits, batch_y)

    # 4. 反向传播
    loss.backward()

    # 5. 更新模型参数
    optimizer.step()


# ========================================
# 模块十：设置训练参数
# ========================================

# 设置训练轮次
epochs = 10

# 记录参数更新次数
step = 0

# 开启训练模式
model.train()

# 检查训练前的模型
show_result(0)

# ========================================
# 模块十一：循环训练模型
# ========================================

for epoch in range(1, epochs + 1):

    # 遍历训练集中的每一个批次
    for batch_x, batch_y in train_loader:

        # 完成一次训练
        train_one_batch(batch_x, batch_y)

        # 记录训练步数
        step += 1

        # 检查第一次更新结果
        if step == 1:

            show_result(step)

    # 每完成一轮训练检查一次效果
    show_result(step)

# ========================================
# 模块十二：预测下一个字符
# ========================================

def next_token(ids, sample=False):

    # 将数字列表转换为二维张量
    tokens = torch.tensor(
        [ids],
        dtype=torch.long
    )

    # 获取最后一个位置的预测分数
    scores = model(tokens)[0, -1]

    # 随机采样
    if sample:

        probs = torch.softmax(scores, dim=-1)

        return torch.multinomial(
            probs, 1
        ).item()

    # 贪心选择
    return torch.argmax(scores).item()

# ========================================
# 模块十三：循环生成文字
# ========================================

def generate(prompt, num_new_tokens, sample=False):

    # 将输入文字编码为数字编号
    ids = tokenizer.encode(prompt)

    # 检查输入是否为空
    if not ids:
        raise ValueError("请至少输入一个字")

    # 生成文字时不需要计算梯度
    with torch.no_grad():

        for _ in range(num_new_tokens):

            # 预测下一个字符
            next_id = next_token(ids, sample)

            # 将新字符编号追加到列表
            ids.append(next_id)

    # 将完整数字序列解码为文字
    return tokenizer.decode(ids)

# ========================================
# 模块十四：进入交互模式
# ========================================

model.eval()

torch.manual_seed(42)

print("\n训练完成。输入开头让模型续写，输入“退出”结束。")


# ========================================
# 模块十五：接收用户输入
# ========================================

while True:

    try:
        prompt = input("\n你输入 > ").strip()

    except (EOFError, KeyboardInterrupt):
        print()
        break

    # 判断是否退出程序
    if prompt in ("退出", "exit", "quit"):
        break

    # 跳过空输入
    if not prompt:
        continue
    # ========================================
    # 模块十六：调用模型生成文字
    # ========================================

    # 获取最后一个字符
    last_char = prompt[-1]

    # 检查最后一个字符是否存在于词表
    if last_char not in tokenizer.vocab:

        print(f"模型没学过结尾的「{last_char}」，试试「我」或「我喜欢」。")

        continue

    # 保留输入文字的前面部分
    prefix = prompt[:-1]

    # 贪心生成
    print("贪心续写 >", prefix + generate(last_char, 12))

    # 随机生成
    print("随机续写 >", prefix + generate(last_char, 12, sample=True))

# ========================================
# 模块十七：计算验证集损失
# ========================================

model.eval()

total_loss = 0.0

total_tokens = 0

with torch.no_grad():

    for val_x, val_y in val_loader:

        # 计算当前批次的平均损失
        loss = batch_loss(model(val_x), val_y)

        # 统计当前批次的预测位置数量
        count = val_y.numel()

        # 累加损失
        total_loss += loss.item() * count

        # 累加预测位置数量
        total_tokens += count

val_loss = total_loss / total_tokens

print(f"验证集平均损失 {val_loss:.6f}")

# ========================================
# 模块十八：创建保存目录
# ========================================

from pathlib import Path

folder = Path(__file__).resolve().parent / "outputs" / "bigram"

folder.mkdir(
    parents=True,
    exist_ok=True
)

# ========================================
# 模块二十：保存模型参数
# ========================================

# 准备测试文字
text = "我喜欢"

# 将测试文字转换为张量
test_x = torch.tensor(
    [tokenizer.encode(text)],
    dtype=torch.long
)

# 保存前进行一次预测
with torch.no_grad():

    scores_before = model(test_x)

# 保存模型及检查数据
torch.save(
    {
        "weights": model.state_dict(),
        "id_to_char": tokenizer.id_to_char,
        "text": text,
        "scores": scores_before,
        "val_loss": val_loss,
    },
    folder / "model.pt"
)

print("已保存到", folder)

# ========================================
# 模块十九：保存训练词表
# ========================================

tokenizer.save_vocab(folder / "vocab.json")