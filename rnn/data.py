"""TinyShakespeare as uint16 token files, either character-level (default) or GPT-2 BPE (tiktoken).

Each tokenizer gets its own subdirectory of data_dir: <data_dir>/<tokenizer>/{train,val}.bin (+ meta.json).
"""
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
VAL_FRACTION = 0.1
TOKENIZERS = ("char", "gpt2")


class CharTokenizer:
    def __init__(self, chars: list[str]):
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.n_vocab = len(chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.chars[i] for i in ids)


class GPT2Tokenizer:
    def __init__(self):
        import tiktoken

        self.enc = tiktoken.get_encoding("gpt2")
        self.n_vocab = self.enc.n_vocab

    def encode(self, s: str) -> list[int]:
        return self.enc.encode_ordinary(s)

    def decode(self, ids) -> str:
        return self.enc.decode(list(ids))


def _atomic_write(path: Path, write):
    # Parallel Modal containers may prepare the same shared volume; never leave a half-written file.
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    write(tmp)
    os.replace(tmp, path)


def _raw_text(data_dir: Path) -> str:
    raw = data_dir / "input.txt"
    if not raw.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write(raw, lambda p: urllib.request.urlretrieve(URL, p))
    return raw.read_text()


def load_tokenizer(data_dir: str | Path, tokenizer: str):
    if tokenizer == "gpt2":
        return GPT2Tokenizer()
    if tokenizer == "char":
        return CharTokenizer(json.loads((Path(data_dir) / tokenizer / "meta.json").read_text())["chars"])
    raise ValueError(f"unknown tokenizer {tokenizer!r}; choose from {TOKENIZERS}")


def prepare(data_dir: str | Path, tokenizer: str = "char") -> Path:
    """Download and tokenize once; later calls just return the tokenizer's directory."""
    data_dir = Path(data_dir)
    out = data_dir / tokenizer
    if all((out / f).exists() for f in ("train.bin", "val.bin", "meta.json")):
        return out
    out.mkdir(parents=True, exist_ok=True)
    text = _raw_text(data_dir)
    if tokenizer == "char":
        meta = {"chars": sorted(set(text))}
        _atomic_write(out / "meta.json", lambda p: p.write_text(json.dumps(meta)))
    else:
        _atomic_write(out / "meta.json", lambda p: p.write_text(json.dumps({"tokenizer": tokenizer})))
    tok = load_tokenizer(data_dir, tokenizer)
    n_val = int(len(text) * VAL_FRACTION)
    for split, chunk in [("train", text[:-n_val]), ("val", text[-n_val:])]:
        ids = np.array(tok.encode(chunk), dtype=np.uint16)
        _atomic_write(out / f"{split}.bin", lambda p: ids.tofile(p))
        print(f"{tokenizer} {split}: {len(ids):,} tokens")
    return out


class TokenData:
    """Random contiguous windows of (input, next-token target) pairs."""

    def __init__(self, data_dir: str | Path, tokenizer: str, device: str):
        tok_dir = prepare(data_dir, tokenizer)
        self.splits = {s: np.fromfile(tok_dir / f"{s}.bin", dtype=np.uint16) for s in ("train", "val")}
        self.tokenizer = load_tokenizer(data_dir, tokenizer)
        self.vocab_size = self.tokenizer.n_vocab
        self.device = device

    def batch(self, split: str, batch_size: int, seq_len: int, generator: np.random.Generator):
        import torch

        data = self.splits[split]
        starts = generator.integers(0, len(data) - seq_len - 1, size=batch_size)
        x = np.stack([data[s:s + seq_len] for s in starts]).astype(np.int64)
        y = np.stack([data[s + 1:s + seq_len + 1] for s in starts]).astype(np.int64)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if self.device.startswith("cuda"):
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)


class CopyTask:
    """Copy-memory task (Hochreiter & Schmidhuber 1997; Arjovsky et al. 2016): a pure long-range credit test.

    Input:  K random symbols from {1..n_symbols}, then delay-1 blanks (0), a delimiter, K blanks.
    Target: blanks everywhere except the last K positions, which must reproduce the K symbols.
    The answer depends only on inputs `delay + K` steps back. A memoryless model gets
    K·log(n_symbols) / (delay + 2K) cross-entropy (`baseline_loss`).
    """

    def __init__(self, delay: int, n_copy: int = 10, n_symbols: int = 8, device: str = "cpu"):
        self.delay, self.k, self.n_symbols, self.device = delay, n_copy, n_symbols, device
        self.vocab_size = n_symbols + 2  # 0 blank, 1..n symbols, n+1 delimiter
        self.seq_len = delay + 2 * n_copy
        self.baseline_loss = n_copy * float(np.log(n_symbols)) / self.seq_len
        self.tokenizer = None

    def batch(self, split: str, batch_size: int, seq_len: int, generator: np.random.Generator):
        import torch

        k, T = self.k, self.seq_len
        sym = generator.integers(1, self.n_symbols + 1, size=(batch_size, k))
        x = np.zeros((batch_size, T), dtype=np.int64)
        y = np.zeros((batch_size, T), dtype=np.int64)
        x[:, :k] = sym
        x[:, T - k - 1] = self.n_symbols + 1
        y[:, T - k:] = sym
        return torch.from_numpy(x).to(self.device), torch.from_numpy(y).to(self.device)
