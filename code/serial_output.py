# -*- coding: utf-8 -*-
"""串行输出模块（serial output）v0.1 · 2026-12-26

方案 v0.2 的规定：**一个端口，按时间槽一个一个说符号**：
  · 槽长 W = 4 步；槽数 S = 4；
  · 槽内该端口的脉冲个数 k ∈ 0..9 → 符号 k（计数编码）；
  · 读出：逐槽计数 → 数字串；验收：exact match（顺序/位数/数值全对）。

用法：
    from serial_output import slot_counts, decode_slots, exact_match
    counts = slot_counts(port_spikes, start=16)          # → [c0, c1, c2, c3]
    s = decode_slots(counts)                            # → "284"
    exact_match(counts, [2, 8, 4])                      # → True
"""
from __future__ import annotations

import numpy as np

W = 4          # 槽长（步）
S = 4          # 槽数（一次最多说几个符号）


def slot_counts(port_spikes: np.ndarray, start: int = 0, w: int = W, s: int = S) -> list[int]:
    """从端口脉冲串 (T,) 或 (T,1) 的 start 步起，逐槽数脉冲。"""
    ps = np.asarray(port_spikes)
    if ps.ndim == 2:
        ps = ps.reshape(ps.shape[0], -1).sum(1)
    out = []
    for k in range(s):
        a = start + k * w
        out.append(int(ps[a:a + w].sum()))
    return out


def decode_slots(counts, base: int = 10) -> str:
    """槽计数 → 数字串（k<base 记一位；超出记 '?'）。"""
    return "".join(str(int(c)) if 0 <= int(c) < base else "?" for c in counts)


def exact_match(counts, target_digits) -> bool:
    """整串 exact match：逐槽计数 == 目标各位（顺序、位数全对）。"""
    t = list(int(d) for d in target_digits)
    if len(t) != len(counts):
        return False
    return all(int(c) == d for c, d in zip(counts, t))


def make_target_slots(digits, s: int = S) -> list[int]:
    """把目标数字串补零到 S 槽（空槽=0）。"""
    d = [int(x) for x in digits]
    return d + [0] * (s - len(d))[:S]


def write_slots_teacher(cur_counts, target_digits, w_out_col, spikes_window, eta=2e-3):
    """（工具）按槽误差给 w_out 一列做归一化小步更新：delta = eta * (target - cur) * rate。
    仅作参考实现；训练循环里可直接用。"""
    d = np.asarray(target_digits, float)
    c = np.asarray(cur_counts, float)
    err = d - c
    sc = np.asarray(spikes_window, float)
    norm = sc.mean() + 1e-9
    return np.clip(w_out_col + eta * err.mean() * sc / norm, 0.0, 1.0)


if __name__ == "__main__":
    # 自检：槽切分 / 读串 / exact match
    ps = np.zeros(32)
    ps[16:18] = 1          # 槽1(16..19)=2
    ps[20:28] = 1          # 槽2(20..23)=4, 槽3(24..27)=4
    c = slot_counts(ps, start=16)
    assert c == [2, 4, 4, 0], c
    assert decode_slots(c) == "2440"
    assert exact_match(c, [2, 4, 4, 0])
    assert not exact_match(c, [4, 2, 4, 0])
    print("serial_output self-test ok:", c, decode_slots(c))
