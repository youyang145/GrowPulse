# -*- coding: utf-8 -*-
"""MNIST 28×28 视野窗口 → 0/1 脉冲序列（每像素 Bernoulli 率编码，独立于网络）。"""

from __future__ import annotations

import numpy as np


def encode_image(image: np.ndarray, T: int = 10, seed: int = 0,
                 gain: float = 1.0) -> np.ndarray:
    """一张 28×28 uint8/float 图 → bool (T,28,28) 脉冲。"""
    img = np.asarray(image, dtype=np.float32)
    if img.shape != (28, 28):
        raise ValueError(f"image shape must be (28,28), got {img.shape}")
    if T <= 0:
        raise ValueError("T must be positive")
    p = np.clip(img / 255.0 * float(gain), 0.0, 1.0)
    rng = np.random.default_rng(int(seed))
    return rng.random((int(T), 28, 28)) < p[None, :, :]


def encode_batch(images: np.ndarray, T: int = 10, seeds=None,
                 gain: float = 1.0) -> np.ndarray:
    """多张图 → bool (B,T,28,28)；seeds 与 images 一一对应。"""
    imgs = np.asarray(images)
    if imgs.ndim != 3 or imgs.shape[1:] != (28, 28):
        raise ValueError("images must be (B,28,28)")
    if seeds is None:
        seeds = list(range(len(imgs)))
    if len(seeds) != len(imgs):
        raise ValueError("seeds length must equal images length")
    return np.stack([encode_image(imgs[i], T=T, seed=int(seeds[i]), gain=gain)
                     for i in range(len(imgs))])
