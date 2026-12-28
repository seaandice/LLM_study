import unittest

import torch

from dataset import LanguageModelDataset
from tokenizer_json import JsonTokenizer


class TestLanguageModelDataset(unittest.TestCase):

    def setUp(self):
        self.tokenizer = JsonTokenizer()
        self.tokenizer.build_vocab("我喜欢学习深度")

    def test_sliding_windows(self):
        data = LanguageModelDataset(["我喜欢学习深度学习"], self.tokenizer, 4)
        self.assertEqual(len(data), 5)
        texts = [self.tokenizer.decode(ids) for ids in data.windows]
        self.assertEqual(texts, [
            "我喜欢学习", "喜欢学习深", "欢学习深度", "学习深度学", "习深度学习"
        ])

    def test_no_window_crosses_documents(self):
        data = LanguageModelDataset(["我喜欢", "学习", "深度学习"], self.tokenizer, 3)
        self.assertEqual(len(data), 1)
        self.assertEqual(self.tokenizer.decode(data.windows[0]), "深度学习")

    def test_shifted_tensors(self):
        data = LanguageModelDataset(["我喜欢学习"], self.tokenizer, 4)
        x, y = data[0]
        self.assertEqual(x.dtype, torch.long)
        self.assertEqual(y.dtype, torch.long)
        self.assertEqual(x.tolist(), [0, 1, 2, 3])
        self.assertEqual(y.tolist(), [1, 2, 3, 4])
        with self.assertRaises(IndexError):
            data[1]

    def test_empty_or_short_documents(self):
        for docs in ([], [""], ["我喜欢学", "习"]):
            with self.subTest(docs=docs):
                self.assertEqual(len(LanguageModelDataset(docs, self.tokenizer, 4)), 0)

    def test_invalid_block_size(self):
        for size in (0, -1, 2.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                LanguageModelDataset(["我喜欢学习"], self.tokenizer, size)

    def test_unknown_character_keeps_its_position(self):
        data = LanguageModelDataset(["我爱学习"], self.tokenizer, 3)
        x, y = data[0]
        unk = self.tokenizer.vocab["<UNK>"]["id"]
        self.assertEqual(x.tolist(), [0, unk, 3])
        self.assertEqual(y.tolist(), [unk, 3, 4])


if __name__ == "__main__":
    unittest.main(verbosity=2)
