# -*- coding: utf-8 -*-
"""数学线 · v29 「接着数」：先数 a（写 a 个）→ 再接着数 b（写 b 个）→ 合起来 a+b · 2026-12-27 00:5x

作者 22:17 原话（v0 本意）：「接着数」；00:00「序列很重要」；原话八「老师从头开始，不只守出口」。

时间轴（T=56，cfg36 立体网，2 条输入纤维 A/B）：
  t=0..3   A 段：a 个脉冲
  t=8..23  **写 1**：端口读痕量 h（来自 A）→ 写 c1 个 → 目标 a（老师带：err1 = a − c1）
  t=24..27 B 段：b 个脉冲；t=24 时痕量清零重新积分
  t=28..55 **写 2（接着数）**：端口读痕量 h（来自 B）→ 写 c2 个 → 目标 b（err2 = b − c2）
  合计写的脉冲 = c1 + c2，目标 = a + b；两段都对 = 接着数对。
老师：逐段（从头带）——每段误差改写读数 w_read（可再叠三因子到内部）；只错才教、归一化小步、每轮 decay。
评：逐段 exact（c1==a 且 c2==b）；另报翻译器（读 h 写阶段）i.i.d. 与留出组合（同前）。
"""
from __future__ import annotations
import time
import numpy as np
import visual3d_full as vf
import math_v8_loop_s1 as v8
import math_v14_inhibition as v14
import math_v17_3d_depth as v17

RHO = 0.93
T = 56
W1 = (8, 24)
WB = 24
W2 = (28, 56)


def sim_v29(net, a, b, p, w_read, rho=RHO, norm_k=0.0):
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
    ps = np.zeros(T); tr = np.zeros((T, n))
    for t in range(T):
        xt = x[t]
        if t == WB: h[:] = 0.0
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
        if W1[0] <= t < W1[1] or t >= W2[0]:
            if norm_k > 0:      # 自适应归一（分裂归一化）：看的是“相对哪些神经元有痕量”，与总量大小无关
                dp = norm_k * float(np.dot(w_read, h)) / (float(h.sum()) + 1e-9)
            else:
                dp = float(np.dot(w_read, h))
            pv = p.lam * pv + dp
            fp = pv >= (p.port_theta + adp)
            ps[t] = float(fp)
            pv = 0.0 if fp else pv
            adp = adp * p.ad_decay + (p.ad_inc if fp else 0.0)
    c1 = int(ps[W1[0]:W1[1]].sum()); c2 = int(ps[W2[0]:W2[1]].sum())
    return dict(c1=c1, c2=c2, ps=ps, tr=tr)


def main(seed=0, epochs=20, lr=0.01, decay=0.02, norm_k=0.0):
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
        o = v16_sim(net, a, b, p, np.zeros(192), learn=True, use=use, **kw)
        net = o["net"]; use = o["use"]
    import math_v16_hormone_async as v16
    net = vf.prune_full(net, (use[0], use[1], np.ones(int((net["w_out"] > 0).sum()))), p)
    pm = net["w_out"][:, 0] > 0
    mask = np.ones(192, dtype=bool)   # 端口读全网痕量（同 v28）
    w_read = np.where(mask, 0.6 * 20.0 / 192.0, 0.0) if norm_k == 0 else np.where(mask, 0.6, 0.0)   # 按神经元数归一（探针发现 .6 全网 → dp≈160 爆饱和）

    def ev(wr):
        ex1 = ex2 = ext = 0; m1 = m2 = 0.0
        for a, b in te:
            o = sim_v29(net, a, b, p, wr, norm_k=norm_k)
            ex1 += int(o["c1"] == a); ex2 += int(o["c2"] == b); ext += int(o["c1"] + o["c2"] == a + b)
            m1 += abs(o["c1"] - a); m2 += abs(o["c2"] - b)
        nn = len(te)
        return ex1 / nn, ex2 / nn, ext / nn, m1 / nn + m2 / nn

    print(f"seed {seed} 教前: 段1={ev(w_read)[0]:.2f} 段2={ev(w_read)[1]:.2f} 总={ev(w_read)[2]:.2f}", flush=True)
    n_fb = 0
    for ep in range(epochs):
        for ti in np.random.default_rng(ep).permutation(len(trn)):
            a, b = trn[ti]
            o = sim_v29(net, a, b, p, w_read, norm_k=norm_k)
            for c, tgt, w0, w1 in ((o["c1"], a, W1[0], W1[1]), (o["c2"], b, W2[0], W2[1])):
                if c != tgt:
                    act = o["tr"][w0:w1].sum(0).astype(float)
                    if act.sum() > 0:
                        rate = act / (act.mean() + 1e-9)
                        w_read = np.where(mask, np.clip(w_read + lr * (tgt - c) * rate * 0.01, 0, 2), 0.0)
                        n_fb += 1
        w_read = np.where(mask, w_read * (1 - decay), 0.0)
        if ep % 5 == 4 or ep == epochs - 1:
            e1, e2, et, mm = ev(w_read)
            print(f"seed {seed} ep{ep+1}: 段1={e1:.2f} 段2={e2:.2f} 总={et:.2f} MAE={mm:.2f} | 反馈 {n_fb}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--norm-k", type=float, default=0.0); ap.add_argument("--epochs", type=int, default=20)
    a_ = ap.parse_args()
    import math_v16_hormone_async as v16
    def v16_sim(net, a, b, p, w_read, learn=False, use=None, **kw):
        return v16.simulate_v15(net, v8.make_input(a, b), p, w_read, learn=learn, use=use, **kw)
    t0 = time.time()
    main(0, epochs=a_.epochs, norm_k=a_.norm_k)
    print(f"用时 {time.time()-t0:.0f}s")
