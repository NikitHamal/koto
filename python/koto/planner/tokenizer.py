"""Custom tokenizer: fixed program vocabulary + data-derived prompt word vocabulary (+ char fallback)."""
from __future__ import annotations

import json
import re
from collections import Counter

from .lang import PROGRAM_TOKENS

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[^\sa-z\d]")
CHARS = [f"c:{c}" for c in "abcdefghijklmnopqrstuvwxyz0123456789"]


def split_words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class Tokenizer:
    PAD, BOS, SEP, EOS, UNK = 0, 1, 2, 3, 4

    def __init__(self, words: list[str]):
        self.words = list(words)
        self.itos = PROGRAM_TOKENS + CHARS + ["w:" + w for w in self.words]
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.n_program = len(PROGRAM_TOKENS)

    @classmethod
    def build(cls, prompts: list[str], max_words: int = 3000, min_count: int = 2) -> "Tokenizer":
        c = Counter(w for p in prompts for w in split_words(p))
        return cls([w for w, n in c.most_common(max_words) if n >= min_count])

    def __len__(self) -> int:
        return len(self.itos)

    def encode_prompt(self, text: str) -> list[int]:
        ids = []
        for w in split_words(text):
            j = self.stoi.get("w:" + w)
            if j is not None:
                ids.append(j)
            else:  # out-of-vocabulary word -> spelled with character tokens
                ids += [self.stoi[f"c:{ch}"] for ch in w if f"c:{ch}" in self.stoi] or [self.UNK]
        return ids

    def encode_program(self, toks: list[str]) -> list[int]:
        return [self.stoi[t] for t in toks]

    def program_id_mask(self) -> list[int]:
        return list(range(self.n_program))

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"words": self.words}, f)

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        with open(path) as f:
            return cls(json.load(f)["words"])
