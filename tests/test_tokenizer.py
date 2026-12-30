import tempfile
import unittest
from pathlib import Path

from model.tokenizer import CharacterTokenizer


class CharacterTokenizerTests(unittest.TestCase):
    def test_encode_decode_round_trip(self) -> None:
        tokenizer = CharacterTokenizer()
        tokenizer.fit(["VaindAI", "こんにちは"])
        text = "VaindAIこんにちは"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_fit_is_deterministic(self) -> None:
        first = CharacterTokenizer()
        second = CharacterTokenizer()
        first.fit(["cab", "abc"])
        second.fit(["abc", "cab"])
        self.assertEqual(first.vocabulary, second.vocabulary)

    def test_unknown_character_raises(self) -> None:
        tokenizer = CharacterTokenizer()
        tokenizer.fit(["abc"])
        with self.assertRaises(ValueError):
            tokenizer.encode("abcd")

    def test_save_and_load(self) -> None:
        tokenizer = CharacterTokenizer()
        tokenizer.fit(["VaindAI", "日本語"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            restored = CharacterTokenizer.load(path)
        text = "VaindAI日本語"
        self.assertEqual(restored.decode(restored.encode(text)), text)


if __name__ == "__main__":
    unittest.main()
