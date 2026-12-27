# -*- coding: utf-8 -*-
"""MNIST 官方四个文件的读取（只读本地 数据/mnist/ 下已下载的 gzip）。

来源：https://storage.googleapis.com/cvdf-datasets/mnist/
训练集 60000，测试集 10000，28×28 灰度 0..255。
"""

from __future__ import annotations

import gzip
import hashlib
import struct
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "数据" / "mnist"
RAW_FILES = {
    "train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
    "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
}


def _path(name: str) -> Path:
    return DATA_DIR / name


def file_md5(name: str) -> str:
    return hashlib.md5(_path(name).read_bytes()).hexdigest()


def _read_images(name: str) -> np.ndarray:
    with gzip.open(_path(name), "rb") as f:
        b = f.read()
    magic = struct.unpack(">I", b[:4])[0]
    if magic != 0x00000803:
        raise ValueError(f"{name}: bad magic {magic:#x}")
    n, rows, cols = struct.unpack(">III", b[4:16])
    arr = np.frombuffer(b, dtype=np.uint8, offset=16)
    if arr.size != n * rows * cols:
        raise ValueError(f"{name}: size mismatch")
    return arr.reshape(n, rows, cols).copy()


def _read_labels(name: str) -> np.ndarray:
    with gzip.open(_path(name), "rb") as f:
        b = f.read()
    magic = struct.unpack(">I", b[:4])[0]
    if magic != 0x00000801:
        raise ValueError(f"{name}: bad magic {magic:#x}")
    n = struct.unpack(">I", b[4:8])[0]
    arr = np.frombuffer(b, dtype=np.uint8, offset=8)
    if arr.size != n:
        raise ValueError(f"{name}: size mismatch")
    return arr.astype(np.int64).copy()


def load_mnist(split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    if split not in RAW_FILES:
        raise ValueError("split must be 'train' or 'test'")
    img_name, label_name = RAW_FILES[split]
    X = _read_images(img_name)
    y = _read_labels(label_name)
    if len(X) != len(y):
        raise ValueError("images/labels length mismatch")
    return X, y


def load_mnist_float(split: str = "train") -> tuple[np.ndarray, np.ndarray]:
    X, y = load_mnist(split)
    return (X.astype(np.float32) / 255.0), y


def class_counts(split: str = "train") -> list[int]:
    _, y = load_mnist(split)
    return np.bincount(y, minlength=10).astype(int).tolist()


if __name__ == "__main__":
    for split in ("train", "test"):
        X, y = load_mnist(split)
        print(split, X.shape, X.dtype, "labels", y.shape, "counts", class_counts(split))
