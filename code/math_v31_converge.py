# -*- coding: utf-8 -*-
"""数学线 · v31「输入侧自组织收敛」：接着数（A/B 两条输入纤维共享投射区，自己长出同一套计数池）· 2026-12-27

作者口径：「都是要他自己发育的吧，肯定走自己发育路线」；认同 v30 的输入侧收敛方案。

诊断（v30_probe2）：A/B 增益差 3~4 倍、段2 卡 .85、留出组合=0，根因是
  build3d 里 in_pos 随机取底面两个相距很远的点 → A/B 入边重叠 Jaccard 仅 0.00~0.44，
  各自招募不同神经元。

v31 不改任何读数/门控/阈值，只让**发育的几何前提**允许汇聚：
  两条输入纤维放在底面相邻位置（同一感受野 input_radius 内），
  其余完全沿用 v17.build3d + v16.simulate_v15 的 R1–R5 局部发育规则，
  让 w_in / w_rec 自己长成共享计数池；读数沿用 v30 的兴奋+抑制有符号三因子（唯一的学习机制）。
"""
from __future__ import annotations
import time
import numpy as np
import visual3d_full as vf
from visual3d import sample_positions
import math_v8_loop_s1 as v8
import math_v14_inhibition as v14
import math_v16_hormone_async as v16
import math_v17_3d_depth as v17
import math_v30_gain_control as v30

RHO = 0.93


def build3d_converge(seed, p, port_r=0.40, in_sep=0.05):
    """与 v17.build3d 同规则，仅把两条输入纤维放在底面相邻位置（in_sep 为两纤维间距），
    让它们的 input_radius 候选区高度重叠，靠 R5 用进增强自己收敛到共享计数池。"""
    rng = np.random.default_rng(int(seed) + 777)
    n = p.n_neurons
    pos = sample_positions(seed, n, p.z_extent)
    # 底面相邻两点（同一局部感受野）
    c = rng.random(2) * (1.0 - in_sep)
    in_pos = np.array([[c[0], c[1], 0.0],
                       [c[0] + in_sep, c[1], 0.0]])
    d_in = np.linalg.norm(pos[:, None, :] - in_pos[None, :, :], axis=2)
    cand = d_in <= max(p.input_radius, 0.30)
    p_step = p.p_try_in * vf.compat_prob(p, p.compat_out)
    formed = np.zeros((n, 2), dtype=bool)
    for _ in range(int(p.t_dev)):
        formed |= (rng.random((n, 2)) < p_step) & cand & ~formed
    d_rec = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    np.fill_diagonal(d_rec, np.inf)
    p_step_rec = p.p_try_rec * vf.compat_prob(p, p.compat_mid) * np.exp(-(d_rec / p.rec_radius) ** 2)
    rec = np.zeros((n, n), dtype=bool)
    for _ in range(int(p.t_dev)):
        rec |= (rng.random((n, n)) < p_step_rec) & ~rec
    port = np.array([[0.5, 0.5, p.z_extent]])
    d_port = np.linalg.norm(pos[:, None, :] - port[None, :, :], axis=2)
    p_step_out = p.p_try_out * vf.compat_prob(p, p.compat_out) * np.exp(-(d_port / port_r) ** 2)
    fo = np.zeros((n, 1), dtype=bool)
    for _ in range(int(p.t_dev)):
        fo |= (rng.random((n, 1)) < p_step_out) & ~fo
    return {"pos": pos, "in_pos": in_pos, "w_in": p.w_input * formed,
            "w_rec": p.w_rec * rec, "w_out": float(p.w_out) * fo,
            "n_neurons": n, "t_dev": int(p.t_dev), "form": "math-v31-converge"}


def build_net(seed=0, in_sep=0.05):
    p = vf.FullParams(n_neurons=192, n_ports=1, w_input=0.45, w_out=0.6, z_extent=1.0,
                      rec_radius=0.25, p_try_rec=0.12, t_dev=8, w_rec=0.25, input_radius=0.40,
                      u_prune=1, ad_inc=1.0, ad_decay=0.95)
    rng = np.random.default_rng(11)
    def ts(n): return [(int(rng.integers(0, 4)), int(rng.integers(0, 4))) for _ in range(n)]
    dev, trn, te = ts(300), ts(400), ts(200)
    net = build3d_converge(seed, p, port_r=0.40, in_sep=in_sep)
    net["inh"] = v14.make_inh(192, 0.0, seed)
    use = (np.zeros(int((net["w_in"] > 0).sum())), np.zeros(int((net["w_rec"] > 0).sum())))
    kw = dict(rho=RHO, inh_w=1.0, k_dep=0.0, async_p=1.0, h_gain=0.0)
    for a, b in dev:
        o = v16.simulate_v15(net, v8.make_input(a, b), p, np.zeros(192), learn=True, use=use, **kw)
        net = o["net"]; use = o["use"]
    net = vf.prune_full(net, (use[0], use[1], np.ones(int((net["w_out"] > 0).sum()))), p)
    return p, net, trn, te


def main(seed=0, in_sep=0.05, epochs=30, lr=0.02, decay=0.01, sym=True, hold=None):
    t0 = time.time()
    v30.set_timeline(sym)
    p, net, trn, te = build_net(seed, in_sep)
    wi = net["w_in"]
    A = set(np.flatnonzero(wi[:, 0] > 0)); B = set(np.flatnonzero(wi[:, 1] > 0))
    jac = len(A & B) / max(1, len(A | B))
    print(f"seed{seed} in_sep={in_sep}: A入边{len(A)} B入边{len(B)} 重叠{len(A&B)} Jaccard={jac:.3f}", flush=True)

    # 留出组合划分（可选）
    if hold == "sum3":
        rng = np.random.default_rng(11)
        def mk(n, filt):
            out = []
            while len(out) < n:
                a, b = int(rng.integers(0, 4)), int(rng.integers(0, 4))
                if filt(a, b): out.append((a, b))
            return out
        trn = mk(400, lambda a, b: a + b <= 3)
        seen = set(trn)
        unseen = [(a, b) for a in range(4) for b in range(4) if (a, b) not in seen]
    else:
        seen = set(); unseen = []

    w_read = np.random.default_rng(seed + 5).normal(0, 0.02, 192)
    W1, W2 = v30.W1, v30.W2

    def ev(pairs):
        ex1 = ex2 = ext = 0; m = 0.0
        c1by = {a: [] for a in range(4)}; c2by = {b: [] for b in range(4)}
        for a, b in pairs:
            o = v30.sim_v30(net, a, b, p, w_read)
            c1by[a].append(o["c1"]); c2by[b].append(o["c2"])
            ex1 += int(o["c1"] == a); ex2 += int(o["c2"] == b)
            ext += int(o["c1"] + o["c2"] == a + b)
            m += abs(o["c1"] - a) + abs(o["c2"] - b)
        n = max(1, len(pairs))
        return ex1/n, ex2/n, ext/n, m/n, {a: round(float(np.mean(c1by[a])), 2) for a in range(4) if c1by[a]}, \
               {b: round(float(np.mean(c2by[b])), 2) for b in range(4) if c2by[b]}

    for ep in range(epochs):
        for ti in np.random.default_rng(ep + seed * 100).permutation(len(trn)):
            a, b = trn[ti]
            o = v30.sim_v30(net, a, b, p, w_read)
            for c, tgt, w0, w1 in ((o["c1"], a, W1[0], W1[1]), (o["c2"], b, W2[0], W2[1])):
                if c != tgt:
                    h = o["hs"][w1 - 1]; hc = h - h.mean()
                    e = float(np.clip(tgt - c, -3, 3))
                    w_read[:] = np.clip(w_read + lr * e * hc / (np.linalg.norm(hc) + 1e-9), -2, 2)
        w_read *= (1 - decay)
        if ep % 10 == 9 or ep == epochs - 1:
            e1, e2, et, mm, d1, d2 = ev(te)
            line = (f"seed{seed} ep{ep+1}: 段1={e1:.2f} 段2={e2:.2f} 总={et:.2f} MAE={mm:.2f} "
                    f"c1={d1} c2={d2} | {time.time()-t0:.0f}s")
            if unseen:
                u1, u2, ut, um, _, _ = ev(unseen)
                line += f" || 留出 段1={u1:.2f} 段2={u2:.2f} 总={ut:.2f} MAE={um:.2f}"
            print(line, flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--in-sep", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--hold", default=None)
    a_ = ap.parse_args()
    main(a_.seed, a_.in_sep, a_.epochs, a_.lr, hold=a_.hold)
