import unittest
from tokenizer_json import JsonTokenizer
class TestMyTokenizer(unittest.TestCase):

    def setUp(self):

        self.tokenizer = JsonTokenizer()

        self.text = "我喜欢人工智能"

        self.tokenizer.build_vocab(self.text)

    def test_build_vocab(self):

        # 检查词表大小
        self.assertEqual(self.tokenizer.vocab_size(), 8)

        # 检查字符编号
        self.assertEqual(self.tokenizer.vocab["我"]["id"], 0)

        # 检查出现次数
        self.assertEqual(self.tokenizer.vocab["我"]["count"], 1)

        # 检查字符概率
        self.assertAlmostEqual(
            self.tokenizer.vocab["我"]["probability"],
            1 / 7
        )

        # 检查未知词元
        self.assertIn("<UNK>", self.tokenizer.vocab)

    def test_encode(self):

        # 准备输入
        text = "我喜欢"

        # 准备预期结果
        expected = [0, 1, 2]

        # 调用编码器
        result = self.tokenizer.encode(text)

        # 比较实际结果和预期结果
        self.assertEqual(result, expected)

    def test_decode(self):

        # 准备输入
        token_ids = [3, 4, 5, 6]

        # 准备预期结果
        expected = "人工智能"

        # 执行解码
        result = self.tokenizer.decode(token_ids)

        # 验证结果
        self.assertEqual(result, expected)

if __name__ == "__main__":

        unittest.main(verbosity=2)