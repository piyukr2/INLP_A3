from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset
from tqdm import tqdm


def _iter_with_progress(iterable, total: int, desc: str, threshold: int = 200000):
    if total >= threshold:
        return tqdm(iterable, total=total, desc=desc, leave=False)
    return iterable


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

@dataclass
class BaseVocab:
    stoi: dict[str, int]
    itos: list[str]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str], unk_token: str = "<unk>") -> list[int]:
        unk_id = self.stoi[unk_token]
        return [self.stoi.get(tok, unk_id) for tok in tokens]

    def decode(self, ids: list[int]) -> list[str]:
        return [self.itos[idx] if 0 <= idx < len(self.itos) else "<unk>" for idx in ids]


class CharVocab(BaseVocab):
    @classmethod
    def build(cls, texts: list[str | list[str]]) -> "CharVocab":
        chars = set()
        for t in texts:
            if isinstance(t, str):
                chars.update(list(t))
            else:
                chars.update(t)
        itos = ["<pad>", "<unk>"] + sorted(chars)
        stoi = {ch: i for i, ch in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)

    @property
    def pad_id(self) -> int:
        return self.stoi["<pad>"]

    def encode_text(self, text: str | list[str]) -> list[int]:
        if isinstance(text, str):
            return self.encode(list(text))
        return self.encode(text)

    def decode_text(self, ids: list[int]) -> str:
        return "".join(self.decode(ids))


class WordVocab(BaseVocab):
    @classmethod
    def build(cls, tokens: list[str], min_freq: int = 1) -> "WordVocab":
        freq: dict[str, int] = {}
        for tok in tokens:
            freq[tok] = freq.get(tok, 0) + 1

        words = sorted([tok for tok, count in freq.items() if count >= min_freq])
        itos = ["<pad>", "<unk>", "<mask>"] + words
        stoi = {tok: i for i, tok in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)

    @property
    def pad_id(self) -> int:
        return self.stoi["<pad>"]

    @property
    def mask_id(self) -> int:
        return self.stoi["<mask>"]


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class CharWindowDataset(Dataset):
    def __init__(self, input_ids: list[int], target_ids: list[int], seq_len: int, stride: int, pad_id: int):
        if len(input_ids) != len(target_ids):
            raise ValueError("input_ids and target_ids must have the same length")
        self.input_ids = input_ids
        self.target_ids = target_ids
        self.seq_len = seq_len
        self.pad_id = pad_id

        self.starts = list(range(0, max(len(input_ids) - seq_len + 1, 1), max(stride, 1)))
        if not self.starts:
            self.starts = [0]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[idx]
        end = start + self.seq_len
        x = self.input_ids[start:end]
        y = self.target_ids[start:end]

        if len(x) < self.seq_len:
            pad_n = self.seq_len - len(x)
            x = x + [self.pad_id] * pad_n
            y = y + [self.pad_id] * pad_n

        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class NextWordDataset(Dataset):
    def __init__(self, token_ids: list[int], context_size: int, pad_id: int):
        if context_size < 1:
            raise ValueError("context_size must be >= 1")
        self.contexts: list[list[int]] = []
        self.targets: list[int] = []

        total = max(0, len(token_ids) - context_size)
        iterator = _iter_with_progress(
            range(context_size, len(token_ids)),
            total=total,
            desc="build next-word dataset",
        )
        for i in iterator:
            context = token_ids[i - context_size : i]
            self.contexts.append(context)
            self.targets.append(token_ids[i])

        self.context_size = context_size
        self.pad_id = pad_id

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        context = self.contexts[idx]
        if len(context) < self.context_size:
            context = [self.pad_id] * (self.context_size - len(context)) + context
        return torch.tensor(context, dtype=torch.long), torch.tensor(self.targets[idx], dtype=torch.long)


class MaskedLanguageModelDataset(Dataset):
    def __init__(
        self,
        token_ids: list[int],
        seq_len: int,
        mask_id: int,
        pad_id: int,
        mask_prob: float,
        seed: int,
        stride: int | None = None,
    ):
        if seq_len < 2:
            raise ValueError("seq_len must be >= 2")

        self.seq_len = seq_len
        self.mask_id = mask_id
        self.pad_id = pad_id
        self.mask_prob = mask_prob
        self.rng = random.Random(seed)

        step = stride if stride is not None else max(1, seq_len // 2)
        self.windows: list[list[int]] = []
        total = (len(token_ids) + step - 1) // step if step > 0 else 0
        iterator = _iter_with_progress(
            range(0, len(token_ids), step),
            total=total,
            desc="build mlm windows",
        )
        for start in iterator:
            chunk = token_ids[start : start + seq_len]
            if not chunk:
                continue
            self.windows.append(chunk)
            if start + seq_len >= len(token_ids):
                break

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        window = self.windows[idx]
        real_len = len(window)
        tokens = list(window)
        labels = [-100] * len(tokens)

        masked_positions: list[int] = []
        for pos in range(real_len):
            if self.rng.random() < self.mask_prob:
                masked_positions.append(pos)

        if not masked_positions and real_len > 0:
            masked_positions = [self.rng.randrange(real_len)]

        for pos in masked_positions:
            labels[pos] = tokens[pos]
            tokens[pos] = self.mask_id

        attention = [1] * len(tokens)
        if len(tokens) < self.seq_len:
            pad_n = self.seq_len - len(tokens)
            tokens += [self.pad_id] * pad_n
            labels += [-100] * pad_n
            attention += [0] * pad_n

        return (
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(attention, dtype=torch.long),
        )


def tokenize_words(text: str, lowercase: bool = False) -> list[str]:
    text = text.strip()
    if lowercase:
        text = text.lower()
    return text.split()
