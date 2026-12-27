# -*- coding: utf-8 -*-
"""数学线 · v32「原生时序·连续接着数」：A/B 先后进同一个自组织计数池，端口一次数出 a+b · 2026-12-27

作者口径：「都是要他自己发育的，肯定走自己发育路线」；认同输入侧收敛方案。

v30/v31 的段2 卡 .80~.81、留出组合=0，根因是人为「分两段 + 中间清零 h」制造了段间残留
（端口适应 adp 带着段1 余温，b=1 过不了阈值）。v31 已让 A/B 投射区自己收敛（Jaccard 0.58~0.85），
但分段结构本身仍是瓶颈。

v32 去掉全部人为结构：完全沿用发育期原生时序（v8.make_input：A 0..a、B 4..4+b、写窗 t≥8），
不清零、不分段、不设门控；A/B 脉冲先后进同一个自组织池，端口连续数出 a+b。
老师用 v30 的兴奋+抑制有符号三因子逐题带（err = (a+b) − c），只错才教。
留出组合检验：训练只给 a+b≤3（或排除部分组合），看没见过的组合能否数对 —— 这是「法则 vs 背答案」的真考验。
"""
from __future__ import annotations
import time
import numpy as np
import math_v8_loop_s1 as v8
import math_v30_gain_control as v30
import math_v31_converge as v31

RHO = 0.93
T = 40
W0 = 8


def sim_v32(net, a, b, p, w_read, rho=RHO):
    n = p.n_neurons
    x = v8.make_input(a, b)                 # 原生时序
    w_in, w_rec = net["w_in"], net["w_rec"]
    ii, ji = np.nonzero(w_in); ir, jr = np.nonzero(w_rec)
    wi = w_in[ii, ji].astype(float); wr = w_rec[ir, jr].astype(float)
    rng = np.random.default_rng(int(p.dev_seed) + 1)
    v = np.zeros(n); ad = np.zeros(n); h = np.zeros(n); ap = np.zeros(n)
    pv = 0.0; adp = 0.0
    tr = np.zeros((T, n)); hs = np.zeros((T, n)); ps = np.zeros(T)
    for t in range(T):
        xt = x[t]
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
        if t >= W0:
            dp = float(np.dot(w_read, h))
            pv = p.lam * pv + dp
            fp = pv >= (p.port_theta + adp)
            ps[t] = float(fp)
            pv = 0.0 if fp else pv
            adp = adp * p.ad_decay + (p.ad_inc if fp else 0.0)
    return dict(c=int(ps[W0:].sum()), tr=tr, hs=hs, ps=ps)


def main(seed=0, in_sep=0.05, epochs=30, lr=0.02, decay=0.01, hold=None):
    t0 = time.time()
    p, net, trn, te = v31.build_net(seed, in_sep)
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
    elif hold == "nosum":     # 训练排除 a>=2 且 b>=2（高和组合），测这些
        rng = np.random.default_rng(11)
        def mk(n, filt):
            out = []
            while len(out) < n:
                a, b = int(rng.integers(0, 4)), int(rng.integers(0, 4))
                if filt(a, b): out.append((a, b))
            return out
        trn = mk(400, lambda a, b: not (a >= 2 and b >= 2))
        seen = set(trn)
        unseen = [(a, b) for a in range(4) for b in range(4) if (a, b) not in seen]
    elif hold == "curriculum":
        rng = np.random.default_rng(11)
        seen = set(); unseen = []
    else:
        seen = set(); unseen = []

    w_read = np.random.default_rng(seed + 5).normal(0, 0.02, 192)

    def ev(pairs):
        ex = 0; m = 0.0; by = {s: [] for s in range(7)}
        for a, b in pairs:
            o = sim_v32(net, a, b, p, w_read)
            s = a + b
            ex += int(o["c"] == s); m += abs(o["c"] - s); by[s].append(o["c"])
        n = max(1, len(pairs))
        return ex/n, m/n, {s: round(float(np.mean(by[s])), 2) for s in range(7) if by[s]}

    e0, m0, d0 = ev(te)
    print(f"seed{seed} hold={hold} 教前: exact={e0:.2f} MAE={m0:.2f} c(s)={d0}", flush=True)
    for ep in range(epochs):
        if hold == "curriculum":
            # 逐步扩展课程：每 8 轮把允许的最大和 +1，全由老师按序带
            cap = min(6, 3 + ep // 8)
            trn = [(a, b) for a in range(4) for b in range(4) if a + b <= cap]
        for ti in np.random.default_rng(ep + seed * 100).permutation(len(trn)):
            a, b = trn[ti]
            o = sim_v32(net, a, b, p, w_read)
            c = o["c"]; tgt = a + b
            if c != tgt:
                h = o["hs"][T - 1]
                hc = h - h.mean()
                e = float(np.clip(tgt - c, -6, 6))
                w_read[:] = np.clip(w_read + lr * e * hc / (np.linalg.norm(hc) + 1e-9), -2, 2)
        w_read *= (1 - decay)
        if ep % 10 == 9 or ep == epochs - 1:
            e, m, d = ev(te)
            line = f"seed{seed} ep{ep+1}: exact={e:.2f} MAE={m:.2f} c(s)={d}"
            if unseen:
                u, um, _ = ev(unseen)
                se, sm, _ = ev(list(seen))
                line += f" | 见过={se:.2f} 留出={u:.2f} (留出MAE={um:.2f})"
            print(line + f" | {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--in-sep", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--hold", default=None)
    a_ = ap.parse_args()
    main(a_.seed, a_.in_sep, a_.epochs, a_.lr, 0.01, a_.hold)
