"""A small, dependency-free character tokenizer for VaindAI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


class CharacterTokenizer:
    """Encode text as character IDs using a deterministic vocabulary."""

    def __init__(self, vocabulary: Iterable[str] | None = None) -> None:
        self._tokens: list[str] = []
        self._token_to_id: dict[str, int] = {}
        if vocabulary is not None:
            self._set_vocabulary(vocabulary)

    def _set_vocabulary(self, vocabulary: Iterable[str]) -> None:
        tokens = list(vocabulary)
        if len(tokens) != len(set(tokens)):
            raise ValueError("Vocabulary contains duplicate tokens.")
        self._tokens = tokens
        self._token_to_id = {token: index for index, token in enumerate(tokens)}

    @property
    def vocabulary_size(self) -> int:
        return len(self._tokens)

    @property
    def vocabulary(self) -> tuple[str, ...]:
        return tuple(self._tokens)

    def fit(self, texts: Iterable[str]) -> None:
        """Build a sorted vocabulary from the supplied training texts."""
        characters: set[str] = set()
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("All training items must be strings.")
            characters.update(text)
        self._set_vocabulary(sorted(characters))

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if not self._token_to_id and text:
            raise ValueError("Tokenizer has no vocabulary. Call fit() or load() first.")
        unknown = sorted(set(text) - self._token_to_id.keys())
        if unknown:
            raise ValueError(f"Text contains unknown characters: {unknown!r}")
        return [self._token_to_id[character] for character in text]

    def decode(self, token_ids: Iterable[int]) -> str:
        characters: list[str] = []
        for token_id in token_ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError("Token IDs must be integers.")
            if token_id < 0 or token_id >= len(self._tokens):
                raise ValueError(f"Token ID out of range: {token_id}")
            characters.append(self._tokens[token_id])
        return "".join(characters)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps({"type": "character", "vocabulary": self._tokens}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharacterTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("type") != "character" or not isinstance(data.get("vocabulary"), list):
            raise ValueError("Invalid character tokenizer file.")
        if not all(isinstance(token, str) and len(token) == 1 for token in data["vocabulary"]):
            raise ValueError("Vocabulary must contain single-character strings.")
        return cls(data["vocabulary"])
