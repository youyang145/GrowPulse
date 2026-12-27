# -*- coding: utf-8 -*-
"""3D 自组织生长视觉测试台 v0.2（执行方【补】实现版）

在 v0.1（visual3d.py：几何概率“一步成型”）之上补三件事：

1. **逐步生长**：`t_dev` 步里，每步每个候选接触点以概率成熟；`t_dev=0` → 没有任何突触。
   接触候选来自 3D 距离（视野→神经元 = 3D 半径内最近的 max_inputs 个像素；
   神经元→神经元 / 神经元→接口 = 3D 距离指数衰减）。不预设层、fan_in、候选边表。
2. **输出自己长通路**：3D 体积边界固定放 `n_ports` 个外部接口（默认顶面 z=z_extent）；
   哪个神经元长过去接到接口由几何 + 生长随机决定，**不指定输出神经元/输出层**。
3. **外部只能读接口**：`external_readout()` 只返回接口收到的 0/1 脉冲（T, n_ports）。

注意：v0.2 的“生长”是几何接触 + 逐步成熟的过渡版（不是生长锥/轴突逐 step 移动的动力学），
只用于把测试台先立住（T1–T8）；更高保真的生长过程留待下一版。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from visual3d import (
    IMAGE_SIZE,
    N_PIXELS,
    Visual3DParams,
    pixel_coords,
    sample_positions,
)


@dataclass(frozen=True)
class GrowParams(Visual3DParams):
    """v0.1 脉冲参数 + 3D 几何参数，再加“发育步数 / 接口”参数（【补】，可改）。"""

    n_neurons: int = 48
    # —— 生长（每步每个候选接触点的成熟概率；0 步 = 无突触）——
    t_dev: int = 6
    p_try_in: float = 0.40      # 视野→神经元 候选接触点的每步成熟概率
    p_try_rec: float = 0.02     # 神经元→神经元 每步成熟概率（再乘 3D 距离衰减）
    p_try_out: float = 0.10     # 神经元→接口 每步成熟概率（再乘 3D 距离衰减）
    # —— 外部接口（固定位置，谁长过去谁成为输出通道）——
    n_ports: int = 3
    port_radius: float = 0.32
    port_theta: float = 0.75    # 接口单元发放阈值（与神经元同量级；0/1 脉冲）
    w_out: float = 0.20         # 接口突触权重


def port_positions(params: GrowParams | None = None, face: str = "top") -> np.ndarray:
    """外部接口的固定 3D 位置：默认在体积顶面（z=z_extent），沿 x 等距排开。"""
    p = params or GrowParams()
    if p.n_ports <= 0:
        return np.zeros((0, 3), dtype=float)
    xs = np.linspace(0.2, 0.8, int(p.n_ports)) if p.n_ports > 1 else np.array([0.5])
    ys = np.full(int(p.n_ports), 0.5)
    zz = np.full(int(p.n_ports), float(p.z_extent) if face == "top" else 0.0)
    return np.column_stack((xs, ys, zz))


def _input_candidates(pos: np.ndarray, pix: np.ndarray, p: GrowParams) -> np.ndarray:
    """每个神经元在 3D 半径内接触最近的至多 max_inputs 个像素（无层、无表）。"""
    n = pos.shape[0]
    d = np.linalg.norm(pos[:, None, :] - pix[None, :, :], axis=2)
    cand = np.zeros(d.shape, dtype=bool)
    for i in range(n):
        cols = np.flatnonzero(d[i] <= p.input_radius)
        if cols.size > p.max_inputs_per_neuron:
            order = np.argsort(d[i, cols], kind="stable")
            cols = cols[order[: p.max_inputs_per_neuron]]
        cand[i, cols] = True
    return cand


def build_from_positions(seed: int, pos: np.ndarray, pix: np.ndarray,
                         params: GrowParams | None = None,
                         port_pos: np.ndarray | None = None) -> dict:
    """给定 3D 位置 / 像素位置 / 接口位置，按生长过程长出连接。

    只依赖 3D 距离 → 整体旋转/平移不变（T1）。随机流只来自 seed。
    """
    p = params or GrowParams()
    pos = np.asarray(pos, dtype=float)
    pix = np.asarray(pix, dtype=float)
    ports = port_positions(p) if port_pos is None else np.asarray(port_pos, dtype=float)
    n = pos.shape[0]
    rng = np.random.default_rng(int(seed))

    # —— 候选接触点（纯几何）——
    cand_in = _input_candidates(pos, pix, p)
    d_rec = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    np.fill_diagonal(d_rec, np.inf)              # 无自连接
    p_step_rec = p.p_try_rec * np.exp(-(d_rec / p.rec_radius) ** 2)
    d_port = np.linalg.norm(pos[:, None, :] - ports[None, :, :], axis=2) if ports.size else \
        np.zeros((n, 0))
    p_step_out = p.p_try_out * np.exp(-(d_port / p.port_radius) ** 2)

    # —— 逐步生长（0 步 → 什么都不长）——
    formed_in = np.zeros(cand_in.shape, dtype=bool)
    formed_rec = np.zeros((n, n), dtype=bool)
    formed_out = np.zeros(p_step_out.shape, dtype=bool)
    for _ in range(int(p.t_dev)):
        t = (rng.random(cand_in.shape) < p.p_try_in) & cand_in & ~formed_in
        formed_in |= t
        t = (rng.random((n, n)) < p_step_rec) & ~formed_rec
        formed_rec |= t
        t = (rng.random(p_step_out.shape) < p_step_out) & ~formed_out
        formed_out |= t

    return {
        "pos": pos,
        "w_in": p.w_input * formed_in,
        "w_rec": p.w_rec * formed_rec,
        "w_out": float(p.w_out) * formed_out,
        "n_neurons": int(n),
        "n_input": int(N_PIXELS),
        "t_dev": int(p.t_dev),
        "port_pos": ports,
    }


def build_visual_network(seed: int, params: GrowParams | None = None) -> dict:
    """按种子在 3D 体积里撒神经元，然后让连接自己长出来（无层、无候选边表）。"""
    p = params or GrowParams()
    pos = sample_positions(seed, p.n_neurons, p.z_extent)
    return build_from_positions(seed, pos, pixel_coords(), p)


def simulate_grow(net: dict, spikes_in: np.ndarray,
                  params: GrowParams | None = None) -> dict:
    """把 (T,28,28) 或 (T,784) 的 0/1 视野脉冲送进 3D 生长网络；接口也按 LIF 接收。"""
    p = params or GrowParams()
    s = np.asarray(spikes_in)
    if s.ndim == 3:
        s = s.reshape(s.shape[0], -1)
    if s.ndim != 2 or s.shape[1] != N_PIXELS:
        raise ValueError("spikes_in must be (T,28,28) or (T,784)")
    w_in, w_rec, w_out = net["w_in"], net["w_rec"], net["w_out"]
    n = w_in.shape[0]
    np_ = w_out.shape[1]
    T = s.shape[0]
    v = np.zeros(n, dtype=float)
    a = np.zeros(n, dtype=float)
    vp = np.zeros(np_, dtype=float)
    train = np.zeros((T, n), dtype=float)
    ports = np.zeros((T, np_), dtype=float)
    for t in range(T):
        drive = w_in @ s[t].astype(float) + w_rec @ a
        v = p.lam * v + drive
        fired = v >= p.theta
        a = fired.astype(float)
        v = np.where(fired, p.v_reset, v)
        train[t] = a
        dp = a @ w_out
        vp = p.lam * vp + dp
        fp = vp >= p.port_theta
        ports[t] = fp.astype(float)
        vp = np.where(fp, 0.0, vp)
    counts = train.sum(axis=0)
    return {
        "spike_train": train,
        "spike_counts": counts,
        "port_spikes": ports,
        "port_counts": ports.sum(axis=0),
        "mean_rate": counts / max(1, T),
        "n_active_neurons": int((counts > 0).sum()),
    }


def external_readout(net: dict, spikes_in: np.ndarray,
                     params: GrowParams | None = None) -> np.ndarray:
    """外部只读接口收到的 0/1 脉冲 (T, n_ports)——看不到网络内部。"""
    return simulate_grow(net, spikes_in, params)["port_spikes"]


def baseline_criteria_grow(net: dict, out: dict) -> dict:
    """3D 生长版五条基线判据（机械可用性，不是任务成绩）。"""
    crit = {
        "能形成": bool((net["w_in"] > 0).any() and (net["w_rec"] > 0).any()),
        "能连上": bool((net["w_out"] > 0).any()),
        "能发放": bool(float(out["spike_counts"].sum()) > 0),
        "能传过去": bool(np.any((net["w_rec"] > 0) & (out["spike_counts"][:, None] > 0))),
        "有响应": bool(float(out["port_spikes"].sum()) > 0),
    }
    crit["全过"] = bool(all(crit.values()))
    return crit


# ---------------------------------------------------------------------------
# 时间尺度的外部读出（作者 2026-12-26 补充：脉冲不是只看累计结果，要看时间）
# ---------------------------------------------------------------------------

def spike_time_features(port_spikes: np.ndarray, n_bins: int = 5) -> dict:
    """把接口收到的 0/1 脉冲串 (T, n_ports) 按**时间**读成特征：

    - first_time: 每个端口的首次发放时刻（无发放 → T）
    - bin_counts: 每个端口在各时间窗里的脉冲数（保留“什么时候发”）
    - n_spikes:   全时段总脉冲数（只作对照，不是主读法）

    只按总计数读会把时间压成一个数：饱和时全 10/10、无发放时全 0，信息都丢了。
    """
    ps = np.asarray(port_spikes, dtype=float)
    if ps.ndim != 2:
        raise ValueError("port_spikes must be (T, n_ports)")
    T, P = ps.shape
    fired = ps > 0.5
    first = np.full(P, T, dtype=int)
    for k in range(P):
        idx = np.flatnonzero(fired[:, k])
        if idx.size:
            first[k] = int(idx[0])
    edges = np.linspace(0, T, int(n_bins) + 1).round().astype(int)
    bins = np.zeros((P, int(n_bins)), dtype=int)
    for b in range(int(n_bins)):
        bins[:, b] = fired[edges[b]:edges[b + 1]].sum(axis=0)
    return {"first_time": first, "first_time_norm": first / max(1, T),
            "bin_counts": bins, "n_spikes": fired.sum(axis=0)}


def time_feature_vector(port_spikes: np.ndarray, n_bins: int = 5) -> np.ndarray:
    """外部固定读法的向量版：时间窗计数（展开）+ 归一化首次发放时间。"""
    f = spike_time_features(port_spikes, n_bins)
    return np.concatenate([f["bin_counts"].ravel().astype(float),
                           f["first_time_norm"].astype(float)])
