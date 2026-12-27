# -*- coding: utf-8 -*-
"""视觉 3D · 全规则发育版 v0.3（把 R1–R5 + 一个稳态接齐；对着作者说的“不完全版”）

相对 visual3d_grow（v0.2）新增：
- R1 阈值发放：LIF，θ=.75（沿用）
- **R2 概率释放**：每个活跃突触每步以 p_release=.7 释放（随机门）
- **R3 兼容性布线**：几何接触 × 兼容度（中继→中继 .6；源→中继/中继→输出 1.0），
  p_form = p_low + (p_high−p_low)·compat，再乘几何衰减
- **R4 发育期修剪**：发育后 use_count < u_prune 的边剪掉
- **R5 用进增强**：被成功使用（前活跃×释放×后发放）→ w += eta（上限 w_max）
- **稳态（新补）**：自适应阈值（发放后阈值临时抬高 ad_inc，逐步衰减 ad_decay×）
  —— 用来把“自持/饱和”压下来（上一轮诊断：cycle 训练后 w_rec .12→.77、活动 31%→62%、自持）

用法（先跑一个冒烟）：
  python3 -X utf8 visual3d_full.py --out ../结果/视觉3D_full_v0.3_2026-12-26
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import visual3d_grow as vg
from visual3d import pixel_coords, sample_positions
from mnist_data import load_mnist
from visual_input import encode_image

N_PIXELS = 784


@dataclass(frozen=True)
class FullParams(vg.GrowParams):
    # R2
    p_release: float = 0.70
    # R3
    compat_mid: float = 0.60       # 中继→中继
    compat_out: float = 1.0        # 中继→输出 / 源→中继
    p_low: float = 0.05
    p_high: float = 0.95
    # R5
    w_max: float = 1.0
    eta: float = 0.02
    # R4
    u_prune: int = 2
    # 稳态（自适应阈值）
    ad_inc: float = 0.50
    ad_decay: float = 0.90
    # 最简单记忆（神经元短时痕迹）：m ← tau_m·m + a；drive += w_m·m（默认关）
    tau_m: float = 0.80
    w_m: float = 0.0


def compat_prob(p: FullParams, compat: float) -> float:
    return p.p_low + (p.p_high - p.p_low) * compat


def build_full(seed: int, p: FullParams | None = None) -> dict:
    """3D 几何候选 × R3 兼容度 → t_dev 步逐步长成（R1–R5 的“形成”部分）。"""
    p = p or FullParams()
    rng = np.random.default_rng(int(seed))
    pos = sample_positions(seed, p.n_neurons, p.z_extent)
    pix = pixel_coords()
    ports = vg.port_positions(p)
    n = p.n_neurons

    # 输入候选：3D 半径内最近 max_inputs 个像素
    d_in = np.linalg.norm(pos[:, None, :] - pix[None, :, :], axis=2)
    cand_in = np.zeros(d_in.shape, dtype=bool)
    for i in range(n):
        cols = np.flatnonzero(d_in[i] <= p.input_radius)
        if cols.size > p.max_inputs_per_neuron:
            cols = cols[np.argsort(d_in[i, cols], kind="stable")[:p.max_inputs_per_neuron]]
        cand_in[i, cols] = True

    d_rec = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    np.fill_diagonal(d_rec, np.inf)
    p_step_rec = p.p_try_rec * compat_prob(p, p.compat_mid) * np.exp(-(d_rec / p.rec_radius) ** 2)
    d_port = np.linalg.norm(pos[:, None, :] - ports[None, :, :], axis=2)
    p_step_out = p.p_try_out * compat_prob(p, p.compat_out) * np.exp(-(d_port / p.port_radius) ** 2)

    formed_in = np.zeros(cand_in.shape, dtype=bool)
    formed_rec = np.zeros((n, n), dtype=bool)
    formed_out = np.zeros(p_step_out.shape, dtype=bool)
    pi = p.p_try_in * compat_prob(p, p.compat_out)     # 源→中继 compat=1.0
    for _ in range(int(p.t_dev)):
        formed_in |= (rng.random(cand_in.shape) < pi) & cand_in & ~formed_in
        formed_rec |= (rng.random((n, n)) < p_step_rec) & ~formed_rec
        formed_out |= (rng.random(p_step_out.shape) < p_step_out) & ~formed_out

    return {
        "pos": pos, "port_pos": ports,
        "w_in": p.w_input * formed_in, "w_rec": p.w_rec * formed_rec,
        "w_out": float(p.w_out) * formed_out,
        "n_neurons": n, "t_dev": int(p.t_dev), "form": "R1-R5+v0.3",
    }


def _edge_idx(w):
    i, j = np.nonzero(w)
    return i, j


def simulate_full(net: dict, spikes_in: np.ndarray, p: FullParams | None = None,
                  learn: bool = False, use: np.ndarray | None = None):
    """全规则一步：R2 概率释放 × R1 阈值 + 稳态（自适应阈值）；learn=True 时做 R5（use += 1; w += eta）。"""
    p = p or FullParams()
    s = np.asarray(spikes_in)
    if s.ndim == 3:
        s = s.reshape(s.shape[0], -1)
    T = s.shape[0]
    n = p.n_neurons
    w_in, w_rec, w_out = net["w_in"].copy(), net["w_rec"].copy(), net["w_out"].copy()
    ii, ji = _edge_idx(w_in); ir, jr = _edge_idx(w_rec); io, jo = _edge_idx(w_out)
    wi_v = w_in[ii, ji]; wr_v = w_rec[ir, jr]; wo_v = w_out[io, jo]
    use_in = np.zeros(len(ii)) if use is None else use[0]
    use_rec = np.zeros(len(ir)) if use is None else use[1]
    use_out = np.zeros(len(io)) if use is None else use[2]
    rng = np.random.default_rng(int(p.dev_seed) + 1)

    v = np.zeros(n); a = np.zeros(n); ad = np.zeros(n); m = np.zeros(n)
    port_v = np.zeros(w_out.shape[1]); port_out = np.zeros(w_out.shape[1])
    adp = np.zeros(w_out.shape[1])          # 端口同样有自适应阈值（不偏心：同一套规则）
    tr = np.zeros((T, n)); ps = np.zeros((T, w_out.shape[1]))
    for t in range(T):
        x = s[t].astype(float)
        g_in = rng.random(len(ii)) < p.p_release
        g_rec = rng.random(len(ir)) < p.p_release
        drive = (np.bincount(ii[g_in], weights=wi_v[g_in] * x[ji[g_in]], minlength=n)
                 + np.bincount(jr[g_rec], weights=wr_v[g_rec] * a[ir[g_rec]], minlength=n))
        if p.w_m > 0:
            drive = drive + p.w_m * m
        th = p.theta + ad
        vn = p.lam * v + drive
        fired = vn >= th
        anew = fired.astype(float)
        v = np.where(fired, p.v_reset, vn)
        tr[t] = anew
        # 自适应阈值：发放后抬高，逐步衰减
        ad = ad * p.ad_decay
        ad[fired] += p.ad_inc

        # R5：被成功使用 → w += eta（上限 w_max）
        if learn:
            used_in = g_in & (x[ji] > 0) & (anew[ii] > 0)
            used_rec = g_rec & (a[ir] > 0) & (anew[jr] > 0)
            wi_v[used_in] = np.minimum(p.w_max, wi_v[used_in] + p.eta)
            wr_v[used_rec] = np.minimum(p.w_max, wr_v[used_rec] + p.eta)
            use_in += used_in; use_rec += used_rec

        # 接口（不吃 R2，沿用 LIF）
        g_out = rng.random(len(io)) < 1.0
        dp = np.bincount(jo[g_out], weights=wo_v[g_out] * anew[io[g_out]],
                         minlength=w_out.shape[1])
        port_v = p.lam * port_v + dp
        fp = port_v >= (p.port_theta + adp)
        ps[t] = fp.astype(float)
        port_v = np.where(fp, 0.0, port_v)
        adp = adp * p.ad_decay
        adp[fp] += p.ad_inc
        if learn and len(io):
            used_out = (anew[io] > 0) & fp[jo]
            wo_v[used_out] = np.minimum(p.w_max, wo_v[used_out] + p.eta)
            use_out += used_out
        a = anew
        m = p.tau_m * m + anew

    net2 = dict(net)
    if learn:
        w_in2 = np.zeros_like(w_in); w_rec2 = np.zeros_like(w_rec); w_out2 = np.zeros_like(w_out)
        w_in2[ii, ji] = wi_v; w_rec2[ir, jr] = wr_v; w_out2[io, jo] = wo_v
        net2["w_in"] = w_in2; net2["w_rec"] = w_rec2; net2["w_out"] = w_out2
    return {"spike_train": tr, "spike_counts": tr.sum(0), "port_spikes": ps,
            "port_counts": ps.sum(0),
            "use": (use_in, use_rec, use_out) if learn else None,
            "net": net2 if learn else net}


def prune_full(net: dict, use_tuple, p: FullParams) -> dict:
    """R4：use < u_prune 的边剪掉。"""
    n = net["w_in"].shape[0]
    net2 = dict(net)
    for k, wname in ((0, "w_in"), (1, "w_rec"), (2, "w_out")):
        w = net[wname].copy()
        if k == 0:
            u = np.zeros(w.shape); ii, jj = _edge_idx(w); u[ii, jj] = use_tuple[0]
        elif k == 1:
            u = np.zeros(w.shape); ii, jj = _edge_idx(w); u[ii, jj] = use_tuple[1]
        else:
            u = np.zeros(w.shape); ii, jj = _edge_idx(w); u[ii, jj] = use_tuple[2]
        w[(w > 0) & (u < p.u_prune)] = 0.0
        net2[wname] = w
    return net2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1]
                                          / "结果" / "视觉3D_full_v0.3_2026-12-26"))
    ap.add_argument("--n-dev", type=int, default=100)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X, y = load_mnist("train")
    tr_ids = np.r_[np.flatnonzero(y == 0)[:50], np.flatnonzero(y == 1)[:50]]
    te_ids = np.r_[np.flatnonzero(y == 0)[80:130], np.flatnonzero(y == 1)[80:130]]
    yte = (y[te_ids] == 1).astype(int)

    p = FullParams(n_neurons=48, n_ports=2)
    net = build_full(0, p)
    e0 = (int((net["w_in"] > 0).sum()), int((net["w_rec"] > 0).sum()), int((net["w_out"] > 0).sum()))

    # 发育：喂 dev 图（R1–R5 全开）→ R4 修剪
    use = (np.zeros(int((net["w_in"] > 0).sum())),
           np.zeros(int((net["w_rec"] > 0).sum())),
           np.zeros(int((net["w_out"] > 0).sum())))
    for i in tr_ids:
        sp = encode_image(X[i], T=10, seed=int(i))
        o = simulate_full(net, sp, p, learn=True, use=use)
        net = o["net"]; use = o["use"]
    e_after_dev = (int((net["w_in"] > 0).sum()), int((net["w_rec"] > 0).sum()), int((net["w_out"] > 0).sum()))
    net = prune_full(net, use, p)
    e_pruned = (int((net["w_in"] > 0).sum()), int((net["w_rec"] > 0).sum()), int((net["w_out"] > 0).sum()))

    # 测：离出 0/1 用脉冲计数最近中心（沿 v0.2 的读法）
    def feats(ids):
        R = []
        for i in ids:
            o = simulate_full(net, encode_image(X[i], T=10, seed=1000 + int(i)), p, learn=False)
            R.append(o["spike_counts"])
        return np.array(R)
    Ftr = feats(tr_ids); Fte = feats(te_ids)
    ytr = (y[tr_ids] == 1).astype(int)
    m0 = Ftr[ytr == 0].mean(0); m1 = Ftr[ytr == 1].mean(0)
    pred = ((Fte - m1) ** 2).sum(1) < ((Fte - m0) ** 2).sum(1)
    acc = float((pred.astype(int) == yte).mean())

    # 活动量 / 是否自持
    o = simulate_full(net, encode_image(X[te_ids[0]], T=10, seed=1000), p, learn=False)
    act = float(o["spike_counts"].sum())
    zero = np.zeros((30, 28, 28), bool)
    o2 = simulate_full(net, np.concatenate([encode_image(X[te_ids[0]], T=10, seed=1000), zero]), p, learn=False)
    tail = o2["spike_train"][10:].sum(1).mean()

    lines = [
        "# 视觉 3D · 全规则发育版 v0.3（R1–R5 + 稳态）冒烟 · 2026-12-26",
        "",
        f"- 时间：{time.strftime('%Y-%m-%d %H:%M')}；用时 {time.time()-t0:.0f}s",
        "- 模型：`sim/visual3d_full.py`；N=48、2 端口；0/1 两类；R1 阈值 / **R2 概率释放 .7** / **R3 兼容**（中继→中继 .6）/ **R4 修剪 use<2** / **R5 用进增强 .02** / **稳态=自适应阈值**（发放 +0.5，逐步 ×.9）",
        "- 发育：喂 100 张（50+50）MNIST 0/1 训练图、每张 T=10 步 → R4 剪 → 再测留出 100 张",
        "",
        "## 结构",
        "",
        "| 时点 | 输入边 | 递归边 | 接口边 |",
        "|---|---:|---:|---:|",
        f"| 生长后（R3）| {e0[0]} | {e0[1]} | {e0[2]} |",
        f"| 发育后（R5 前后）| {e_after_dev[0]} | {e_after_dev[1]} | {e_after_dev[2]} |",
        f"| R4 修剪后 | {e_pruned[0]} | {e_pruned[1]} | {e_pruned[2]} |",
        "",
        "## 活动 / 结果",
        "",
        f"- 一张图内部发放：{act:.0f} / 480（v0.2 未训 149、cycle 297）",
        f"- 输入停后 30 步尾部发放/步：{tail:.1f}（v0.2 cycle 是 32/步的大自持）",
        f"- 0/1 留出 acc（最近中心，没经过出口老师）：{acc:.3f}",
        "",
        "## 怎么读",
        "- 这是把 R1–R5 全部接上后的**第一口冒烟**：先看‘规则都在、还能不能学’；",
        "- 还没接出口老师 / 循环训练（那是 v0.2 的做法）；要不要在 v0.3 上重跑一遍老师反馈/循环训练 再看。",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
