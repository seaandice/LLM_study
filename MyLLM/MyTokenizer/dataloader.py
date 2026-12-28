"""第三天任务四、五：分批读取训练样本，核对输入和下一字目标。"""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import LanguageModelDataset, load_data


# 模块一：复用训练词表，分别为两组文档建立滑动窗口
def create_dataloaders(block_size=4, batch_size=3, *, shuffle_train=True, seed=42):
    tokenizer, train_documents, val_documents = load_data()
    train_dataset = LanguageModelDataset(train_documents, tokenizer, block_size)
    val_dataset = LanguageModelDataset(val_documents, tokenizer, block_size)

    if len(train_dataset) == 0:
        raise ValueError("训练集没有完整窗口，请减小 block_size 或补充训练文本")

    # 模块二：训练时打乱样本顺序，固定种子可以复现实验。
    # 演示顺序取样时，传入 shuffle_train=False。
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        drop_last=False,
        generator=torch.Generator().manual_seed(seed),
    )

    # 验证集保持原顺序，最后一批不满 batch_size 也保留。
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    return tokenizer, train_loader, val_loader


# 模块三：完整遍历一轮，核对每批数据，留下第一批用于查看
def inspect_epoch(loader, name):
    sample_count = 0
    batch_count = 0
    last_size = 0
    first_batch = None

    for x, y in loader:
        if x.ndim != 2 or x.shape != y.shape or x.shape[1] != loader.dataset.block_size:
            raise ValueError(f"{name}输入和目标的形状有误")
        if x.dtype != torch.long or y.dtype != torch.long:
            raise ValueError(f"{name}词元编号应为 torch.long")
        if not torch.equal(x[:, 1:], y[:, :-1]):
            raise ValueError(f"{name}输入与目标没有正确错开一位")

        if first_batch is None:
            first_batch = (x, y)

        batch_count += 1
        last_size = x.shape[0]
        sample_count += last_size

    if sample_count != len(loader.dataset):
        raise ValueError(f"{name}实际读取数量与数据集大小不一致")

    print(f"{name}一轮共 {sample_count} 条样本，{batch_count} 批，最后一批 {last_size} 条")
    return first_batch


# 模块四：解码整个批次，每一行是一对输入和目标
def describe_batch(tokenizer, batch):
    x, y = batch
    return {
        "shape": list(x.shape),
        "X": x.tolist(),
        "Y": y.tolist(),
        "输入文字": [tokenizer.decode(row) for row in x.tolist()],
        "目标文字": [tokenizer.decode(row) for row in y.tolist()],
    }


# 模块五：只在直接运行脚本时检查和保存样例，导入时不会消耗训练批次
if __name__ == "__main__":
    tokenizer, train_loader, val_loader = create_dataloaders()
    print("词表大小:", tokenizer.vocab_size())
    print("每批样本数:", train_loader.batch_size)
    print("输入序列长度:", train_loader.dataset.block_size)

    examples = {}
    for name, loader in [("训练集", train_loader), ("验证集", val_loader)]:
        batch = inspect_epoch(loader, name)
        if batch is None:
            print(f"{name}没有完整窗口，跳过样例展示")
            continue

        x, y = batch
        info = describe_batch(tokenizer, batch)
        examples[name] = info
        print("第一批 X、Y 形状:", x.shape, y.shape)
        print("首行输入:", x[0], info["输入文字"][0])
        print("首行目标:", y[0], info["目标文字"][0])

    print(f"若每个训练批次更新一次，一轮将更新 {len(train_loader)} 次。")
    print("本次只读取数据，实际参数更新次数为 0。")

    output_path = Path(__file__).resolve().parent / "outputs" / "batch_example.json"
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存第一批样例:", output_path)
