# -*- coding: utf-8 -*-
"""数学线 · v14 抑制性神经元（和兴奋性同一套规则自己长）· 2026-12-26 23:4x

作者 23:37–23:38：「为什么我们人的神经元就不会这样？……我们要完善一部分，因为本来想对比人、想模拟但
要灵活一点、能计算机好用、不能完全照搬。修改一下看看，也让它自己长」

v10 在 N=384 崩（rec 3505 条边、没有抑制、全群雪崩）。本轮加**抑制性神经元**：
  - 出生时就定表型：随机 `inh_frac`（默认 .25）比例的神经元是抑制性（表型，不是布线）；
  - **同一套规则自己长**：3D 几何接触 × R3 兼容度长输入边/递归边/端口边 → R2 概率释放 → R4 用不够就剪 → R5 用进增强 → 自适应阈值；完全同 v10，只是**抑制性神经元发出的突触符号为负**（drive 减）；
  - 端口读痕量只读兴奋性神经元的痕量（w_read 在兴奋性上教）。
对照：v10（无抑制）N=48/96/192/384 的结果在 v13。
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import math_v8_loop_s1 as v8
import math_v10_trace_counter as v10
import visual3d_full as vf

RHO = 0.93


def make_inh(n: int, frac: float, seed: int) -> np.ndarray:
    if frac <= 0:
        return np.zeros(n, dtype=bool)
    rng = np.random.default_rng(int(seed) + 31)
    inh = np.zeros(n, dtype=bool)
    k = max(1, int(round(frac * n)))
    inh[rng.choice(n, size=k, replace=False)] = True
    return inh


def simulate_v14(net, x, p, w_read, learn=False, use=None, rho=RHO, inh_w=1.0):
    """v10 同规则 + 抑制性突触（抑制性前级 → drive 取负）。"""
    Tn = x.shape[0]
    n = p.n_neurons
    w_in, w_rec = net["w_in"].copy(), net["w_rec"].copy()
    inh = net["inh"]
    ii, ji = np.nonzero(w_in)
    ir, jr = np.nonzero(w_rec)
    wi_v = w_in[ii, ji].astype(float)
    wr_v = w_rec[ir, jr].astype(float)
    # 递归边符号：前级(in) 是抑制性 → 负
    rec_sgn = np.where(inh[jr], -float(inh_w), 1.0)
    use_in = np.zeros(len(ii)) if use is None else use[0]
    use_rec = np.zeros(len(ir)) if use is None else use[1]
    rng = np.random.default_rng(int(p.dev_seed) + 1)

    v = np.zeros(n); ad = np.zeros(n); h = np.zeros(n); a_prev = np.zeros(n)
    port_v = 0.0; adp = 0.0
    tr = np.zeros((Tn, n)); ps = np.zeros(Tn)
    for t in range(Tn):
        xt = x[t].astype(float)
        gin = rng.random(len(ii)) < p.p_release
        grec = rng.random(len(ir)) < p.p_release
        drive = (np.bincount(ii[gin], weights=wi_v[gin] * xt[ji[gin]], minlength=n)
                 + np.bincount(jr[grec], weights=wr_v[grec] * rec_sgn[grec] * a_prev[ir[grec]], minlength=n))
        th = p.theta + ad
        vn = p.lam * v + drive
        fired = vn >= th
        anew = fired.astype(float)
        v = np.where(fired, p.v_reset, vn)
        tr[t] = anew
        ad = ad * p.ad_decay
        ad[fired] += p.ad_inc
        if learn:
            used_in = gin & (xt[ji] > 0) & (anew[ii] > 0)
            used_rec = grec & (a_prev[ir] > 0) & (anew[jr] > 0)
            wi_v[used_in] = np.minimum(p.w_max, wi_v[used_in] + p.eta)
            wr_v[used_rec] = np.minimum(p.w_max, wr_v[used_rec] + p.eta)
            use_in += used_in; use_rec += used_rec
        a_prev = anew
        h = rho * h + anew
        if t >= v10.WSTART:
            dp = float(np.dot(w_read, h))
            port_v = p.lam * port_v + dp
            fp = port_v >= (p.port_theta + adp)
            ps[t] = float(fp)
            port_v = 0.0 if fp else port_v
            adp = adp * p.ad_decay + (p.ad_inc if fp else 0.0)
    net2 = dict(net)
    if learn:
        w_in2 = np.zeros_like(w_in); w_rec2 = np.zeros_like(w_rec)
        w_in2[ii, ji] = wi_v; w_rec2[ir, jr] = wr_v
        net2["w_in"] = w_in2; net2["w_rec"] = w_rec2
    return {"spike_train": tr, "port_spikes": ps, "counts": tr.sum(1),
            "use": (use_in, use_rec) if learn else None, "net": net2}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1]
                                          / "结果" / "数学v14_抑制性神经元_2026-12-26"))
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--decay", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--rho", type=float, default=RHO)
    ap.add_argument("--port-r", type=float, default=1.2)
    ap.add_argument("--inh-frac", type=float, default=0.25)
    ap.add_argument("--inh-w", type=float, default=1.0)   # 抑制性突触的强度倍数（抑制性电流常更强）
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--seeds", default="0")
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = vf.FullParams(n_neurons=args.n, n_ports=1, w_input=0.45, w_out=0.6)
    rng = np.random.default_rng(11)
    def trial_set(nn):
        return [(int(rng.integers(0, 4)), int(rng.integers(0, 4))) for _ in range(nn)]
    dev, trn, te = trial_set(300), trial_set(400), trial_set(200)

    lines = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        net = v8.build_v8(seed, p, port_r=args.port_r)
        net["inh"] = make_inh(args.n, args.inh_frac, seed)
        port_mask = net["w_out"][:, 0] > 0
        e0 = (int((net["w_in"] > 0).sum()), int((net["w_rec"] > 0).sum()), int((net["w_out"] > 0).sum()))
        use = (np.zeros(e0[0]), np.zeros(e0[1]))
        for a, b in dev:
            o = simulate_v14(net, v8.make_input(a, b), p, np.zeros(p.n_neurons), learn=True, use=use, rho=args.rho, inh_w=args.inh_w)
            net = o["net"]; use = o["use"]
        use3 = (use[0], use[1], np.zeros(int((net["w_out"] > 0).sum())))
        net = vf.prune_full(net, use3, p)
        e1 = (int((net["w_in"] > 0).sum()), int((net["w_rec"] > 0).sum()), int((net["w_out"] > 0).sum()))
        mask_read = port_mask & (~net["inh"])        # 端口读痕量：只读兴奋性神经元的生长端口边
        if not mask_read.any():
            mask_read = ~net["inh"]
        w_read = np.where(mask_read, float(p.w_out), 0.0)

        def predict(w_read, pairs):
            ex = 0; ae = 0.0; act = 0.0
            for a, b in pairs:
                o = simulate_v14(net, v8.make_input(a, b), p, w_read, rho=args.rho, inh_w=args.inh_w)
                c = int(o["port_spikes"][v10.WSTART:v10.WEND].sum())
                ex += int(c == a + b); ae += abs(c - (a + b)); act += o["counts"][8:].mean()
            return ex / len(pairs), ae / len(pairs), act / len(pairs)

        ex0, ae0, act0 = predict(w_read, te)
        n_fb = 0
        for ep in range(args.epochs):
            for t in np.random.default_rng(ep).permutation(len(trn)):
                a, b = trn[t]; y = a + b
                o = simulate_v14(net, v8.make_input(a, b), p, w_read, rho=args.rho, inh_w=args.inh_w)
                c = int(o["port_spikes"][v10.WSTART:v10.WEND].sum())
                act = v10.trace_mean_all(o["spike_train"], args.rho)
                if act.sum() > 0:
                    rate = act / (act.mean() + 1e-9)
                    if c != y:
                        w_read = np.where(mask_read, np.clip(w_read + args.lr * (y - c) * rate * 0.01, 0.0, 2.0), 0.0)
                        n_fb += 1
            w_read = np.where(mask_read, w_read * (1 - args.decay), 0.0)
        ex1, ae1, act1 = predict(w_read, te)
        s = (f"seed {seed} N={args.n} inh={args.inh_frac} 激励边 {e0}→{e1} 读{int(mask_read.sum())}条 | "
             f"教前 exact={ex0:.2f} MAE={ae0:.2f} 活性={act0:.1f} | **教后 exact={ex1:.2f} MAE={ae1:.2f} 活性={act1:.1f}** | 反馈 {n_fb}")
        lines.append(s); print(s, flush=True)

    head = ["# 数学线 · v14 抑制性神经元（自己长）+ 痕量计数器 · 2026-12-26", "",
            f"- 用时 {time.time()-t0:.0f}s；脚本 `sim/math_v14_inhibition.py`；N={args.n} inh={args.inh_frac} "
            f"port_r={args.port_r} lr={args.lr} epochs={args.epochs} rho={args.rho}",
            "- 抑制性神经元：随机表型、同一套 R1–R5+几何生长；其发出突触符号为负；端口读只读兴奋性；",
            "- 指标：exact=写阶段端口计数==a+b；活性=8..39 平均发放/步（看有没有雪崩）。", ""] + lines
    (out / "summary.md").write_text("\n".join(head) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
