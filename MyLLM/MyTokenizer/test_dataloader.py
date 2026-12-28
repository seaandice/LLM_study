import unittest
from unittest.mock import patch

import torch
from torch.utils.data import RandomSampler, SequentialSampler

from dataloader import create_dataloaders, describe_batch, inspect_epoch
from tokenizer_json import JsonTokenizer


class TestDataLoader(unittest.TestCase):
    def setUp(self):
        # 用固定的小语料检查分批逻辑，修改项目语料不影响这些测试。
        self.tokenizer = JsonTokenizer()
        self.tokenizer.build_vocab("我喜欢学习人工智能")
        data = (self.tokenizer, ["我喜欢学习人工智能"], ["我喜欢学习人工智能"])
        source = patch("dataloader.load_data", return_value=data)
        self.load_data = source.start()
        self.addCleanup(source.stop)

    def test_batch_shapes_and_tail(self):
        _, train, val = create_dataloaders()
        for loader in (train, val):
            self.assertEqual(len(loader.dataset), 5)
            self.assertEqual(len(loader), 2)
            self.assertIs(loader.dataset.tokenizer, self.tokenizer)
            sizes = []
            for x, y in loader:
                sizes.append(len(x))
                self.assertEqual(x.shape, (len(x), 4))
                self.assertEqual(x.dtype, torch.long)
                self.assertEqual(y.dtype, torch.long)
                self.assertTrue(torch.equal(x[:, 1:], y[:, :-1]))
            self.assertEqual(sizes, [3, 2])

    def test_decode_ordered_batch(self):
        tok, train, val = create_dataloaders(shuffle_train=False)
        for loader in (train, val):
            info = describe_batch(tok, next(iter(loader)))
            self.assertEqual(info["输入文字"], ["我喜欢学", "喜欢学习", "欢学习人"])
            self.assertEqual(info["目标文字"], ["喜欢学习", "欢学习人", "学习人工"])

    def test_shuffle_is_reproducible_and_preserves_pairs(self):
        _, train, val = create_dataloaders(seed=15)
        _, repeat, _ = create_dataloaders(seed=15)
        self.assertIsInstance(train.sampler, RandomSampler)
        self.assertIsInstance(val.sampler, SequentialSampler)

        def pairs(loader):
            return [(a.tolist(), b.tolist()) for x, y in loader for a, b in zip(x, y)]

        expected = pairs(val)
        for _ in range(2):
            actual = pairs(train)
            self.assertEqual(actual, pairs(repeat))
            self.assertCountEqual(actual, expected)
            self.assertEqual(pairs(val), expected)

    def test_empty_training_set(self):
        self.load_data.return_value = self.tokenizer, ["我喜欢"], []
        with self.assertRaisesRegex(ValueError, "训练集没有完整窗口"):
            create_dataloaders()

    def test_short_validation_set(self):
        self.load_data.return_value = self.tokenizer, ["我喜欢学习"], ["我"]
        _, train, val = create_dataloaders(batch_size=8)
        self.assertEqual(next(iter(train))[0].shape, (1, 4))
        self.assertIsNone(inspect_epoch(val, "验证集"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
