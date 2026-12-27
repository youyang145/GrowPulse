# -*- coding: utf-8 -*-
"""数学线 · v30 「抑制侧增益控制」：接着数（写1=a → 写2=b → 总=a+b）· 2026-12-27

诊断（v30_diag）已证：写窗末痕量 h 线性读 a = 1.000，但总量 Σh 非单调
（0/25.6/30.6/25.2）→ a 编码在 h 的**空间模式**里，不在总量里。
v29 的老师只做全正缩放（w_read 一起涨落），学不出正负分开的空间读数 → 饱和/丢量值。

v30 按作者「抑制那边下手」：
  - 读数侧有**兴奋纤维 + 抑制纤维**：w_read 可正可负，范围 [-wmax, wmax]；
  - 抑制池 = 群体平均痕量 h̄（对应皮层反馈抑制/侧抑的归一化项）；
  - 老师逐段带（err1=a−c1, err2=b−c2），三因子局部规则：
        Δw_i = lr · e · (h_i − h̄)      （e = 有界误差信号，h_i−h̄ = 局部痕量减抑制池）
    只错才教、小步、每轮 decay；c1/c2 是端口按 dp 累积的发放次数。
  - 两段共用同一套读数 w_read（同一套「数数」机制），才算学会数数而非背两段。
"""
from __future__ import annotations
import time
import numpy as np
import visual3d_full as vf
import math_v8_loop_s1 as v8
import math_v14_inhibition as v14
import math_v16_hormone_async as v16
import math_v17_3d_depth as v17
import math_v29_count_on as v29

RHO = 0.93
T = 56
W1 = (8, 24)
WB = 24
W2 = (28, 56)


def set_timeline(sym=False):
    """sym=True：两段完全对称（输入后隔4步、写16步），A/B 面对同样的痕量衰减与端口适应。"""
    global T, W1, WB, W2
    if sym:
        T, W1, WB, W2 = 48, (8, 24), 24, (32, 48)
    else:
        T, W1, WB, W2 = 56, (8, 24), 24, (28, 56)


def build_net(seed=0):
    p = vf.FullParams(n_neurons=192, n_ports=1, w_input=0.45, w_out=0.6, z_extent=1.0,
                      rec_radius=0.25, p_try_rec=0.12, t_dev=8, w_rec=0.25, input_radius=0.40,
                      u_prune=1, ad_inc=1.0, ad_decay=0.95)
    rng = np.random.default_rng(11)
    def ts(n): return [(int(rng.integers(0, 4)), int(rng.integers(0, 4))) for _ in range(n)]
    dev, trn, te = ts(300), ts(400), ts(200)
    net = v17.build3d(seed, p, port_r=0.40); net["inh"] = v14.make_inh(192, 0.0, seed)
    use = (np.zeros(int((net["w_in"] > 0).sum())), np.zeros(int((net["w_rec"] > 0).sum())))
    kw = dict(rho=RHO, inh_w=1.0, k_dep=0.0, async_p=1.0, h_gain=0.0)
    for a, b in dev:
        o = v16.simulate_v15(net, v8.make_input(a, b), p, np.zeros(192), learn=True, use=use, **kw)
        net = o["net"]; use = o["use"]
    net = vf.prune_full(net, (use[0], use[1], np.ones(int((net["w_out"] > 0).sum()))), p)
    return p, net, trn, te


def sim_v30(net, a, b, p, w_read, beta=0.0, norm_k=0.0, thr_beta=0.0, gate=0, clear_h=True, rho=RHO):
    """与 v29 同动力学；端口驱动 dp = w_read·h − beta·Σh；
    norm_k>0 时做除法归一化 dp = norm_k·(w_read·h)/(Σh+eps)；
    thr_beta>0 时端口阈值随群体痕量自适应抬高 θ0 + thr_beta·Σh（稳态/抑制性增益控制，吸收 A/B 通道增益差）。"""
    n = p.n_neurons
    x = np.zeros((T, 2))
    x[0:a, 0] = 1.0
    x[24:24 + b, 1] = 1.0
    w_in, w_rec = net["w_in"], net["w_rec"]
    ii, ji = np.nonzero(w_in); ir, jr = np.nonzero(w_rec)
    wi = w_in[ii, ji].astype(float); wr = w_rec[ir, jr].astype(float)
    rng = np.random.default_rng(int(p.dev_seed) + 1)
    v = np.zeros(n); ad = np.zeros(n); h = np.zeros(n); ap = np.zeros(n)
    pv = 0.0; adp = 0.0
    ps = np.zeros(T); tr = np.zeros((T, n)); hs = np.zeros((T, n))
    for t in range(T):
        xt = x[t]
        if t == WB and clear_h:
            h[:] = 0.0
            # 段间门控（基底节 clear gate，PBWM）：清掉段1 残留，让段2 在干净基线上数
            if gate >= 1: adp = 0.0                    # 输出门复位
            if gate >= 2: ad = ad * 0.1                # 压掉神经元适应余温
            if gate >= 3: v = v * 0.1
        gin = rng.random(len(ii)) < p.p_release
        grec = rng.random(len(ir)) < p.p_release
        drive = (np.bincount(ii[gin], weights=wi[gin] * xt[ji[gin]], minlength=n)
                 + np.bincount(jr[grec], weights=wr[grec] * ap[ir[grec]], minlength=n))
        th = p.theta + ad
        vn = p.lam * v + drive
        fired = vn >= th
        anew = fired.astype(float)
        v = np.where(fired, p.v_reset, vn)
        tr[t] = anew
        ad = ad * p.ad_decay; ad[fired] += p.ad_inc
        ap = anew
        h = rho * h + anew
        hs[t] = h
        if W1[0] <= t < W1[1] or t >= W2[0]:
            if norm_k > 0:
                dp = norm_k * float(np.dot(w_read, h)) / (float(h.sum()) + 1e-9)
            else:
                dp = float(np.dot(w_read, h)) - beta * float(h.sum())
            pv = p.lam * pv + dp
            fp = pv >= (p.port_theta + adp + thr_beta * float(h.sum()))
            ps[t] = float(fp)
            pv = 0.0 if fp else pv
            adp = adp * p.ad_decay + (p.ad_inc if fp else 0.0)
    c1 = int(ps[W1[0]:W1[1]].sum()); c2 = int(ps[W2[0]:W2[1]].sum())
    return dict(c1=c1, c2=c2, ps=ps, tr=tr, hs=hs)


def main(seed=0, epochs=30, lr=0.02, decay=0.01, beta=0.0, wmax=2.0, eb=3.0,
         share=True, sym=False, norm_k=0.0, thr_beta=0.0, gamma=1.0, gate=0, clear_h=True, verbose=True):
    t0 = time.time()
    set_timeline(sym)
    p, net, trn, te = build_net(seed)
    w_read = np.zeros(192)
    w_read2 = np.zeros(192) if not share else w_read
    # 初值：带小随机，让兴奋/抑制方向能破对称
    rng0 = np.random.default_rng(seed + 5)
    w_read[:] = rng0.normal(0, 0.02, 192)

    def ev(wr, wr2):
        ex1 = ex2 = ext = 0; m1 = m2 = 0.0
        c1_by = {a: [] for a in range(4)}
        c2_by = {b: [] for b in range(4)}
        for a, b in te:
            o = sim_v30(net, a, b, p, wr, beta=beta, norm_k=norm_k, thr_beta=thr_beta, gate=gate, clear_h=clear_h)
            c1_by[a].append(o["c1"]); c2_by[b].append(o["c2"])
            ex1 += int(o["c1"] == a); ex2 += int(o["c2"] == b); ext += int(o["c1"] + o["c2"] == a + b)
            m1 += abs(o["c1"] - a); m2 += abs(o["c2"] - b)
        nn = len(te)
        dist = {a: round(float(np.mean(c1_by[a])), 2) for a in range(4)}
        dist2 = {b: round(float(np.mean(c2_by[b])), 2) for b in range(4)}
        return ex1 / nn, ex2 / nn, ext / nn, m1 / nn + m2 / nn, dist, dist2

    e1, e2, et, mm, d, d2 = ev(w_read, w_read2)
    if verbose:
        print(f"seed {seed} beta={beta} lr={lr} share={share} 教前: 段1={e1:.2f} 段2={e2:.2f} 总={et:.2f} MAE={mm:.2f} c1(a)={d} c2(b)={d2}", flush=True)
    n_fb = 0
    for ep in range(epochs):
        for ti in np.random.default_rng(ep + seed * 100).permutation(len(trn)):
            a, b = trn[ti]
            o = sim_v30(net, a, b, p, w_read, beta=beta, norm_k=norm_k, thr_beta=thr_beta, gate=gate, clear_h=clear_h)
            for c, tgt, w0, w1, w in ((o["c1"], a, W1[0], W1[1], w_read),
                                      (o["c2"], b, W2[0], W2[1], w_read2)):
                if c != tgt:
                    h = o["hs"][w1 - 1]           # 写窗末痕量
                    hc = h - gamma * h.mean()     # 减抑制池（群体均值）；gamma<1 保留一部分全局增益
                    denom = float(np.linalg.norm(hc)) + 1e-9
                    e = float(np.clip(tgt - c, -eb, eb))
                    w[:] = np.clip(w + lr * e * hc / denom, -wmax, wmax)
                    n_fb += 1
        w_read *= (1 - decay)
        if not share: w_read2 *= (1 - decay)
        if ep % 5 == 4 or ep == epochs - 1:
            e1, e2, et, mm, d, d2 = ev(w_read, w_read2)
            if verbose:
                print(f"seed {seed} ep{ep+1}: 段1={e1:.2f} 段2={e2:.2f} 总={et:.2f} MAE={mm:.2f} "
                      f"c1(a)={d} c2(b)={d2} | 反馈 {n_fb} | {time.time()-t0:.0f}s", flush=True)
    return dict(seed=seed, e1=e1, e2=e2, et=et, mae=mm, dist=d, dist2=d2)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--decay", type=float, default=0.01)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--wmax", type=float, default=2.0)
    ap.add_argument("--eb", type=float, default=3.0)
    ap.add_argument("--no-share", action="store_true")
    ap.add_argument("--sym", action="store_true")
    ap.add_argument("--norm-k", type=float, default=0.0)
    ap.add_argument("--thr-beta", type=float, default=0.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--gate", type=int, default=0)
    ap.add_argument("--no-clear", action="store_true")
    a_ = ap.parse_args()
    main(seed=a_.seed, epochs=a_.epochs, lr=a_.lr, decay=a_.decay, beta=a_.beta,
         wmax=a_.wmax, eb=a_.eb, share=not a_.no_share, sym=a_.sym, norm_k=a_.norm_k,
         thr_beta=a_.thr_beta, gamma=a_.gamma, gate=a_.gate, clear_h=not a_.no_clear)
