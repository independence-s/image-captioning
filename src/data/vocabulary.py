"""Word-level vocabulary for image captions."""

import re
from collections import Counter


class Vocabulary:
    SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")

    def __init__(self, words=()):
        self.itos = list(self.SPECIAL_TOKENS) + list(words)
        self.stoi = {word: index for index, word in enumerate(self.itos)}
        self.pad_idx = self.stoi["<pad>"]
        self.bos_idx = self.stoi["<bos>"]
        self.eos_idx = self.stoi["<eos>"]
        self.unk_idx = self.stoi["<unk>"]

    def __len__(self):
        return len(self.itos)

    @staticmethod
    def tokenize(caption):
        """Lowercase words and punctuation without external tokenizer data."""
        return re.findall(r"\w+|[^\w\s]", caption.lower(), flags=re.UNICODE)

    @classmethod
    def build(cls, captions, min_freq=1):
        if min_freq < 1:
            raise ValueError("min_freq must be at least 1")
        counts = Counter(token for caption in captions for token in cls.tokenize(caption))
        words = sorted(word for word, count in counts.items()
                       if count >= min_freq and word not in cls.SPECIAL_TOKENS)
        return cls(words)

    def encode(self, caption):
        """Return BOS, word IDs, then EOS for teacher forcing."""
        return ([self.bos_idx]
                + [self.stoi.get(token, self.unk_idx) for token in self.tokenize(caption)]
                + [self.eos_idx])

    def decode(self, ids):
        """Return readable tokens, stopping at EOS and ignoring BOS/PAD."""
        words = []
        for index in ids:
            if index == self.eos_idx:
                break
            if index in (self.pad_idx, self.bos_idx):
                continue
            words.append(self.itos[index] if 0 <= index < len(self.itos) else "<unk>")
        return " ".join(words)
