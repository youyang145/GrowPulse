# -*- coding: utf-8 -*-
"""3D 自组织视觉 spiking 测试台 v0.1（执行方建议版）

- 视觉视野窗口：28×28 像素在 z=0 的平面（784 个输入通道，spike 输入由 visual_input 产生）。
- 内部神经元：N 个，随机位置在 3D 盒子 [0,1]×[0,1]×[0,z_extent] 内；**没有层、没有 fan_in、没有预设候选边表**。
- 连接由 3D 几何自组织：
    · 视野 → 神经元：神经元在 3D 距离 `input_radius` 内接触局部像素（最多 max_inputs 个），局部感受野自然出现；
    · 神经元 → 神经元：3D 距离越近接触概率越高，P = rec_contact_p·exp(-(d/rec_radius)²)，随机形成有向突触。
- 脉冲：0/1 LIF（阈值 theta、泄漏 lam、发放后重置 0）；输入由视觉脉冲驱动；无预设输出层。
- 输出（v0.1 临时）：全群神经元每步脉冲；不指定“输出神经元/输出层”。外部可读标准、输出自己长通路在后续版本接。

本文件只是自组织视觉测试台的第一步：先验证 3D 几何/自主连接/脉冲能跑，不急着报任务准确率。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from minimal_sim import Params

IMAGE_SIZE = 28
N_PIXELS = IMAGE_SIZE * IMAGE_SIZE


@dataclass(frozen=True)
class Visual3DParams(Params):
    """沿用 v0.1 脉冲参数；新增的只是 3D 几何/视觉连接参数（【补】，可改）。"""
    n_neurons: int = 48
    z_extent: float = 0.20           # 3D 体积的 z 厚度（x,y∈[0,1]）
    input_radius: float = 0.24       # 视野→神经元的 3D 接触半径
    max_inputs_per_neuron: int = 16  # 每个神经元最多接触多少像素
    rec_radius: float = 0.45         # 神经元之间的接触尺度
    rec_contact_p: float = 0.10      # 最近处的接触概率（按 3D 距离衰减）
    w_input: float = 0.15            # 输入突触初始权重
    w_rec: float = 0.12             # 递归突触初始权重
    t_steps: int = 10                # 每张图给多少步脉冲
    input_gain: float = 1.0


def pixel_coords() -> np.ndarray:
    """28×28 视野窗口里 784 个像素的 3D 坐标（z=0 平面）。"""
    idx = np.arange(N_PIXELS)
    rows = idx // IMAGE_SIZE
    cols = idx % IMAGE_SIZE
    return np.column_stack(((cols + 0.5) / IMAGE_SIZE,
                            (rows + 0.5) / IMAGE_SIZE,
                            np.zeros(N_PIXELS)))


def sample_positions(seed: int, n_neurons: int, z_extent: float) -> np.ndarray:
    """在 3D 盒子中随机放 N 个神经元；不是平铺/分层。"""
    rng = np.random.default_rng(int(seed))
    return np.column_stack((rng.random(n_neurons),
                            rng.random(n_neurons),
                            rng.random(n_neurons) * float(z_extent)))


def build_visual_network(seed: int, params: Visual3DParams | None = None) -> dict:
    """按 3D 位置/距离/接触自组织出网络（无层、无固定候选边表）。"""
    p = params or Visual3DParams()
    rng = np.random.default_rng(int(seed))
    pos = sample_positions(seed, p.n_neurons, p.z_extent)
    pix = pixel_coords()

    # 视野 → 神经元：3D 距离内的局部像素（最多 max_inputs 个）
    d_in = np.linalg.norm(pos[:, None, :] - pix[None, :, :], axis=2)
    w_in = np.zeros((p.n_neurons, N_PIXELS), dtype=float)
    for i in range(p.n_neurons):
        cand = np.flatnonzero(d_in[i] <= p.input_radius)
        if cand.size > p.max_inputs_per_neuron:
            cand = rng.choice(cand, size=p.max_inputs_per_neuron, replace=False)
        w_in[i, cand] = float(p.w_input)

    # 神经元之间：3D 距离近→接触概率高；有向、无自连接
    d_rec = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    prob = p.rec_contact_p * np.exp(-(d_rec / p.rec_radius) ** 2)
    np.fill_diagonal(prob, 0.0)
    mask = rng.random((p.n_neurons, p.n_neurons)) < prob
    np.fill_diagonal(mask, False)
    w_rec = np.where(mask, float(p.w_rec), 0.0)

    return {
        "pos": pos,
        "w_in": w_in,
        "w_rec": w_rec,
        "n_neurons": int(p.n_neurons),
        "n_input": N_PIXELS,
    }


def simulate(net: dict, spikes_in: np.ndarray, params: Visual3DParams | None = None) -> dict:
    """把 (T,28,28) 或 (T,784) 的 0/1 视野脉冲送进 3D 网络；返回每步全群脉冲。"""
    p = params or Visual3DParams()
    s = np.asarray(spikes_in)
    if s.ndim == 3:
        s = s.reshape(s.shape[0], -1)
    if s.ndim != 2 or s.shape[1] != N_PIXELS:
        raise ValueError("spikes_in must be (T,28,28) or (T,784)")
    T = s.shape[0]
    n = p.n_neurons
    v = np.zeros(n, dtype=float)
    a = np.zeros(n, dtype=float)
    train = np.zeros((T, n), dtype=float)
    for t in range(T):
        drive = net["w_in"] @ s[t].astype(float) + net["w_rec"] @ a
        v = p.lam * v + drive
        fired = v >= p.theta
        a = fired.astype(float)
        v = np.where(fired, p.v_reset, v)
        train[t] = a
    counts = train.sum(axis=0)
    return {
        "spike_train": train,
        "spike_counts": counts,
        "mean_rate": counts / max(1, T),
        "n_active_neurons": int((counts > 0).sum()),
    }


def run_one(net_seed: int, image: np.ndarray, image_seed: int = 0,
            params: Visual3DParams | None = None) -> dict:
    """编码一张 28×28 图并跑一次网络。图像脉冲用 encode_image（rate 编码）。"""
    from visual_input import encode_image
    p = params or Visual3DParams()
    net = build_visual_network(net_seed, p)
    spikes_in = encode_image(image, T=p.t_steps, seed=image_seed, gain=p.input_gain)
    out = simulate(net, spikes_in, p)
    out["spikes_in"] = spikes_in
    out["net"] = net
    return out
