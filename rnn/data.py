"""Character-level Tiny Shakespeare, with a contiguous 90/10 train/val split."""
from pathlib import Path
import os
import tempfile
import urllib.request

import numpy as np
import torch

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def prepare(data_dir: str | Path) -> Path:
    path = Path(data_dir) / "input.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
        try:
            urllib.request.urlretrieve(URL, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


class TokenData:
    def __init__(self, data_dir: str | Path):
        text = prepare(data_dir).read_text(encoding="utf-8")
        self.chars = sorted(set(text))
        lookup = {c: i for i, c in enumerate(self.chars)}
        tokens = np.array([lookup[c] for c in text], dtype=np.int64)
        split = int(0.9 * len(tokens))
        self.splits = {"train": tokens[:split], "val": tokens[split:]}
        self.vocab_size = len(self.chars)

    def batch(self, split: str, batch_size: int, seq_len: int, rng: np.random.Generator):
        """CPU windows; only the current microbatch is transferred to the GPU."""
        data = self.splits[split]
        if seq_len < 1 or seq_len >= len(data):
            raise ValueError(f"seq_len must be between 1 and {len(data) - 1} for {split}")
        starts = rng.integers(len(data) - seq_len, size=batch_size)
        x = np.stack([data[s:s + seq_len] for s in starts])
        y = np.stack([data[s + 1:s + seq_len + 1] for s in starts])
        return torch.from_numpy(x), torch.from_numpy(y)
