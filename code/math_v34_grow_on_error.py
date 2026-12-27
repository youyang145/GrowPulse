# -*- coding: utf-8 -*-
"""数学线 · v34「在错误里自己长大」：完全复用 v32 自有内核，只解开 n_neurons 这道锁 · 2026-12-27

作者口径（01:43–01:46）：
  「不要锁死模型规模，继续让他发育，看他自己摸索出来为止……」
  「在不断训练中、不断反馈中自己成长，不断成长不断在训练中以及错误中不断发育积累，这才叫真正的发育成长。」
  「之前一堆坑和有用结果直接拿来用……我们是创新，不一定要沿用前人，应该有自己独特的方式了。」

v33 照搬前人（20%抑制/k_dep/异步/赫布/调质）反而从 v32 的 1.00 退到 .62，是一次证伪。
所以 v34 全部退回到**我们自己验证有效的 v32 内核**：
  - 动力学 = v32.sim_v32（原生时序连续接着数、不清零不分段不门控、端口一次数 a+b）；
  - 几何 = v31.build3d_converge（3D 立体、输入侧自组织收敛、R3 兼容布线）；
  - 老师 = v30 兴奋+抑制有符号三因子、只错才教。
唯一新增（我们自己的成长规则）：**规模不锁**——从 n0 起步，全范围在线出题，
  当最近窗口还错、当前池子区分度不够时，按同一套 R3 几何在活跃区附近补 1 个神经元，
  新神经元立刻参加下一轮计数，w_read 补近似 0 的初值不扰动已学读数。
  规模只由「错了没、够不够用」决定，n_cap 仅为防内存软帽、不是能力上限。

最后接翻译器：只翻译网络的话（端口/痕量特征 → 概念 a+b），不做题、每网重训、顺便训练，
以翻译器读出为主评价。
"""
from __future__ import annotations
import time
import numpy as np
from dataclasses import replace
import visual3d_full as vf
from visual3d import sample_positions
import math_v8_loop_s1 as v8
import math_v31_converge as v31
import math_v32_count_sum as v32

IN_SEP = 0.05
PORT_R = 0.40


def make_params(n):
    return vf.FullParams(n_neurons=n, n_ports=1, w_input=0.45, w_out=0.6, z_extent=1.0,
                         rec_radius=0.25, p_try_rec=0.12, t_dev=8, w_rec=0.25, input_radius=0.40,
                         u_prune=1, ad_inc=1.0, ad_decay=0.95)


def build_init(seed, n0, in_sep=IN_SEP):
    """与 v31.build_net 完全同口径，仅 n_neurons 用 n0；不预设上限。"""
    p = make_params(n0)
    rng = np.random.default_rng(11)
    def ts(n): return [(int(rng.integers(0, 4)), int(rng.integers(0, 4))) for _ in range(n)]
    dev, trn, te = ts(300), ts(400), ts(200)
    net = v31.build3d_converge(seed, p, port_r=PORT_R, in_sep=in_sep)
    # 发育期 R5 用进增强 + R4 修剪（与 v31 完全相同，只是规模是 n0）
    from math_v14_inhibition import make_inh
    import math_v16_hormone_async as v16
    net["inh"] = make_inh(n0, 0.0, seed)
    use = (np.zeros(int((net["w_in"] > 0).sum())), np.zeros(int((net["w_rec"] > 0).sum())))
    kw = dict(rho=0.93, inh_w=1.0, k_dep=0.0, async_p=1.0, h_gain=0.0)
    for a, b in dev:
        o = v16.simulate_v15(net, v8.make_input(a, b), p, np.zeros(n0), learn=True, use=use, **kw)
        net = o["net"]; use = o["use"]
    net = vf.prune_full(net, (use[0], use[1], np.ones(int((net["w_out"] > 0).sum()))), p)
    return p, net, trn, te


def grow_one(net, p, pressure, rng):
    """在压力区（高痕量神经元附近）按 v31 同一套 R3 几何补 1 个神经元，保留全部旧权重。"""
    n = net["n_neurons"]
    pos = net["pos"]
    w = np.clip(pressure, 0, None)
    center = (pos * w[:, None]).sum(0) / (w.sum() + 1e-9)
    new_pos = np.clip(center + rng.normal(0, 0.12, (1, 3)), 0.02, p.z_extent - 0.02)
    pos2 = np.vstack([pos, new_pos])
    n2 = n + 1
    in_pos = net["in_pos"]
    port_pos = np.array([[0.5, 0.5, p.z_extent]])
    # 入边 / 出口边：同一套几何×兼容概率
    d_in = np.linalg.norm(new_pos[:, None, :] - in_pos[None, :, :], axis=2)
    cand = d_in <= max(p.input_radius, 0.30)
    p_step = p.p_try_in * vf.compat_prob(p, p.compat_out)
    formed = np.zeros((1, 2), dtype=bool)
    for _ in range(int(p.t_dev)):
        formed |= (rng.random((1, 2)) < p_step) & cand & ~formed
    d_port = np.linalg.norm(new_pos[:, None, :] - port_pos[None, :, :], axis=2)
    p_out = p.p_try_out * vf.compat_prob(p, p.compat_out) * np.exp(-(d_port / PORT_R) ** 2)
    fo = np.zeros((1, 1), dtype=bool)
    for _ in range(int(p.t_dev)):
        fo |= (rng.random((1, 1)) < p_out) & ~fo
    # 递归边：新↔旧 全按同一套距离衰减
    d_rec = np.linalg.norm(pos2[:, None, :] - pos2[None, :, :], axis=2)
    np.fill_diagonal(d_rec, np.inf)
    p_rec = p.p_try_rec * vf.compat_prob(p, p.compat_mid) * np.exp(-(d_rec / p.rec_radius) ** 2)
    rec2 = np.zeros((n2, n2), dtype=bool)
    rec2[:n, :n] = net["w_rec"] > 0
    for _ in range(int(p.t_dev)):
        rec2 |= (rng.random((n2, n2)) < p_rec) & ~rec2
    net2 = dict(net)
    net2.update(pos=pos2, w_in=np.vstack([net["w_in"], p.w_input * formed]),
                w_rec=p.w_rec * rec2, w_out=np.vstack([net["w_out"], float(p.w_out) * fo]),
                n_neurons=n2)
    return net2, replace(p, n_neurons=n2)


def main(seed=0, n0=48, steps=4000, lr=0.02, decay=0.01, grow_err_thr=0.45,
         win=200, grow_every=30, n_cap=400, verbose=True):
    t0 = time.time()
    p, net, trn, te = build_init(seed, n0)
    w_read = np.random.default_rng(seed + 5).normal(0, 0.02, net["n_neurons"])
    grng = np.random.default_rng(seed + 7777)
    all_pairs = [(a, b) for a in range(4) for b in range(4)]
    rng = np.random.default_rng(seed + 999)
    born = 0; win_err = []

    def ev(pairs):
        ex = 0; m = 0.0; by = {s: [] for s in range(7)}
        for a, b in pairs:
            o = v32.sim_v32(net, a, b, p, w_read)
            ex += int(o["c"] == a + b); m += abs(o["c"] - (a + b)); by[a + b].append(o["c"])
        nn = max(1, len(pairs))
        return ex / nn, m / nn, {s: round(float(np.mean(by[s])), 2) for s in range(7) if by[s]}

    for k in range(steps):
        a, b = all_pairs[int(rng.integers(0, len(all_pairs)))]
        o = v32.sim_v32(net, a, b, p, w_read)
        c = o["c"]; tgt = a + b
        err = tgt - c
        if err != 0:
            h = o["hs"][v32.T - 1]; hc = h - h.mean()
            e = float(np.clip(err, -6, 6))
            w_read[:] = np.clip(w_read + lr * e * hc / (np.linalg.norm(hc) + 1e-9), -2, 2)
        win_err.append(int(err != 0))
        if len(win_err) > win: win_err.pop(0)
        # 我们自己的成长规则：连续窗口还错、当前池子不够用 → 补 1 个神经元
        if (len(win_err) == win and np.mean(win_err) > grow_err_thr
                and net["n_neurons"] < n_cap and k % grow_every == 0):
            net, p = grow_one(net, p, o["hs"][v32.T - 1], grng)
            w_read = np.concatenate([w_read, grng.normal(0, 0.02, 1)])
            born += 1
            win_err = []
        if verbose and ((k + 1) % 1000 == 0 or k == steps - 1):
            e, m, d = ev(all_pairs)
            print(f"seed{seed} 第{k+1:4d}题: n={net['n_neurons']:3d}(+{born}) "
                  f"近{win}错={sum(win_err):3d} | 全题 exact={e:.2f} MAE={m:.2f} c(s)={d} | {time.time()-t0:.0f}s",
                  flush=True)
    return dict(seed=seed, net=net, p=p, w_read=w_read, p0=p, born=born, ev=ev)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n0", type=int, default=48)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--grow-err-thr", type=float, default=0.45)
    ap.add_argument("--win", type=int, default=200)
    ap.add_argument("--grow-every", type=int, default=30)
    ap.add_argument("--n-cap", type=int, default=400)
    a_ = ap.parse_args()
    main(seed=a_.seed, n0=a_.n0, steps=a_.steps, lr=a_.lr,
         grow_err_thr=a_.grow_err_thr, win=a_.win, grow_every=a_.grow_every, n_cap=a_.n_cap)
