import random
import unittest

import torch

from rank_fingerprint.construction import _valid_piece, select_greedy_token, select_ranked_token


class TokenFilterTest(unittest.TestCase):
    def test_punctuation_and_whitespace(self):
        for piece in [",", "!", "。", "，", "—", "…", "hello,", "don't", " word。", "+", "_", " ", "\n", "\ufffd"]:
            with self.subTest(piece=piece):
                self.assertFalse(_valid_piece(piece))
        for piece in [" hello", "world", "中文", "123"]:
            with self.subTest(piece=piece):
                self.assertTrue(_valid_piece(piece))

    def test_both_selection_paths_filter_punctuation(self):
        class Tokenizer:
            all_special_ids = []

            def decode(self, ids, **kwargs):
                return [",", "word!", " hello"][ids[0]]

        probabilities = torch.tensor([0.5, 0.3, 0.2])
        tokenizer = Tokenizer()
        self.assertEqual(select_greedy_token(probabilities, tokenizer)[0], 2)
        self.assertEqual(select_ranked_token(probabilities, tokenizer, 1, 3, [], random.Random(42))[0], 2)
        with self.assertRaisesRegex(ValueError, "No valid token"):
            select_ranked_token(probabilities, tokenizer, 1, 2, [], random.Random(42))
