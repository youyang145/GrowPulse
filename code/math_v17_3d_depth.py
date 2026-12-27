# -*- coding: utf-8 -*-
"""数学线 · v10 短期记忆=计数器（痕量当"数到几"，写阶段由它维持、写完自己停）· 2026-12-26 23:2x

作者 23:15/23:16：「到 6 那边封顶……短期记忆没有利用好」
                    「短时记忆是知道现在运行到哪一步；草稿本是具体实算的数字」

v8 的 self 循环是"自激吸引子"：一活跃就被稳态钳在 ~10-11/步，y=5/6 分不出（强度封顶）。
v10 换一种短期记忆用法 —— **痕量积分读数**（不做自激回灌）：
  1. 输入阶段（t=0..7，A 段 0..3 放 a 个、B 段 4..7 放 b 个）：神经元按 v0.3 规则发放；
  2. **短期痕量** h ← ρ·h + a（ρ=.93，每神经元一条，无回灌）——把"这段时间总共发放了多少"积分下来；
  3. **写阶段（t≥8）**：端口不再看当下发放，而是 **读痕量**：port drive = Σ_j w_out[j]·h[j]
     （端口阈值 .75 + 自身稳态 adp 照旧）——痕量越高/越多神经元有痕量，写得越久；
  4. **写完自己停**：h 衰减到 0 → drive 没了 → 端口不再发 → "写够了"（不需要外部 y 喊停）；
  5. 老师（同 v8 口径）：槽末（t=8..39）端口计数 c 与 y 差 → 归一化小步改 w_out（只调 R4 留下的边），只错才教、每轮 decay。
     另可选 --reward 答对给奖励（通路级：对写阶段活跃的痕量加一点）。

指标：exact = 写阶段端口总计数 == a+b；另报 0 vs 1..6 的计数分布、活性/痕量、写完步。
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import math_v8_loop_s1 as v8
import visual3d_full as vf
from visual3d import sample_positions


def build3d(seed, p, port_r=0.35):
    """**立体**自组织：体积 z=z_extent(默 1.0，立方)；输入纤维在底面 z=0，端口在顶面中央 z=z_extent；
    递归连接只在 3D 近邻（rec_radius）内长 → 信号要经过多跳才能从底到顶（深度由几何长出来，不指定层）。"""
    rng = np.random.default_rng(int(seed) + 777)
    n = p.n_neurons
    pos = sample_positions(seed, n, p.z_extent)
    in_pos = np.column_stack([rng.random((2, 2)), np.zeros(2)])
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
            "n_neurons": n, "t_dev": int(p.t_dev), "form": "math-v17-3d"}


def hop_stats(net):
    from collections import deque
    n = net["w_rec"].shape[0]
    src = np.flatnonzero((net["w_in"] > 0).any(1)); dst = np.flatnonzero(net["w_out"][:, 0] > 0)
    adj = [np.flatnonzero(net["w_rec"][:, j] > 0) for j in range(n)]
    dist = np.full(n, -1); q = deque()
    for s_ in src: dist[s_] = 0; q.append(s_)
    while q:
        u = q.popleft()
        for v_ in adj[u]:
            if dist[v_] < 0: dist[v_] = dist[u] + 1; q.append(v_)
    dd = dist[dst]
    if not (dd >= 0).any(): return -1.0, 0.0
    return float(dd[dd >= 0].mean()), float((dd >= 0).mean())

K = 2
T_IN = 8            # 输入段 0..7（A 0..3 / B 4..7）
T = 40
WSTART = 8          # 写阶段从 t=8 开始（输入后）
WEND = T
RHO = 0.93          # 短期痕量衰减


def simulate_v10(net, x, p, w_out, learn=False, use=None, rho=RHO):
    """v8 的神经规则（无循环回灌）+ 痕量积分 + 端口读痕量。

    net: 只用 w_in / w_rec；w_out 是外部传入的端口读痕量权重 (48,)（只调 R4 留下的边）。
    返回 spike_train (T,n), port_spikes (T,), counts (T,), h_end (mean trace at end), n_fired.
    """
    Tn = x.shape[0]
    n = p.n_neurons
    w_in, w_rec = net["w_in"].copy(), net["w_rec"].copy()
    ii, ji = np.nonzero(w_in); ir, jr = np.nonzero(w_rec)
    wi_v = w_in[ii, ji].astype(float); wr_v = w_rec[ir, jr].astype(float)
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
                 + np.bincount(jr[grec], weights=wr_v[grec] * a_prev[ir[grec]], minlength=n))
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
        # 短期痕量：积分（无回灌）
        h = rho * h + anew
        # 写阶段：端口读痕量
        if t >= WSTART:
            dp = float(np.dot(w_out, h))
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
            "h_end": float(h.mean()), "use": (use_in, use_rec) if learn else None, "net": net2}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1]
                                          / "结果" / "数学v17_立体3D_2026-12-26"))
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--reward", type=float, default=0.0)
    ap.add_argument("--decay", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--rho", type=float, default=RHO)
    ap.add_argument("--port-r", type=float, default=0.35)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--read-mask", default="port", choices=["port", "all"])
    ap.add_argument("--z", type=float, default=1.0)
    ap.add_argument("--rec-r", type=float, default=0.25)
    ap.add_argument("--p-try-rec", type=float, default=0.08)
    ap.add_argument("--w-rec", type=float, default=0.12)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = vf.FullParams(n_neurons=args.n, n_ports=1, w_input=0.45, w_out=0.6,
                      z_extent=args.z, rec_radius=args.rec_r, p_try_rec=args.p_try_rec, w_rec=args.w_rec)
    rng = np.random.default_rng(11)
    def trial_set(nn):
        return [(int(rng.integers(0, 4)), int(rng.integers(0, 4))) for _ in range(nn)]
    dev, trn, te = trial_set(300), trial_set(400), trial_set(200)

    lines = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        net = build3d(seed, p, port_r=args.port_r)
        e0 = (int((net["w_in"] > 0).sum()), int((net["w_rec"] > 0).sum()), int((net["w_out"] > 0).sum()))
        h0 = hop_stats(net)
        port_mask = net["w_out"][:, 0] > 0            # 生长的端口边（R4 之前的）
        use = (np.zeros(e0[0]), np.zeros(e0[1]))
        for a, b in dev:
            o = simulate_v10(net, v8.make_input(a, b), p, np.zeros(p.n_neurons), learn=True, use=use, rho=args.rho)
            net = o["net"]; use = o["use"]
        # 用同一套 R4 剪 in/rec（w_out 另算：端口读痕量的边 = R4 后留下的输入边）
        use3 = (use[0], use[1], np.zeros(int((net["w_out"] > 0).sum())))
        net = vf.prune_full(net, use3, p)
        e1 = (int((net["w_in"] > 0).sum()), int((net["w_rec"] > 0).sum()), int((net["w_out"] > 0).sum()))
        use_pr = args.read_mask == "port" and bool(port_mask.any())
        mask_read = port_mask if use_pr else (net["w_out"][:, 0] > 0)
        if not mask_read.any():
            mask_read = np.ones(p.n_neurons, dtype=bool)
        w_read = np.where(mask_read, float(p.w_out), 0.0)
        n_read = int(mask_read.sum())

        def predict(w_read, pairs):
            ex = 0; ae = 0.0; cs = []
            for i, (a, b) in enumerate(pairs):
                o = simulate_v10(net, v8.make_input(a, b), p, w_read, rho=args.rho)
                c = int(o["port_spikes"][WSTART:WEND].sum())
                cs.append(c); ex += int(c == a + b); ae += abs(c - (a + b))
            return ex / len(pairs), ae / len(pairs), np.array(cs)

        ex0, ae0, _ = predict(w_read, te)
        n_fb = 0; n_rw = 0
        for ep in range(args.epochs):
            for t in np.random.default_rng(ep).permutation(len(trn)):
                a, b = trn[t]; y = a + b
                o = simulate_v10(net, v8.make_input(a, b), p, w_read, rho=args.rho)
                c = int(o["port_spikes"][WSTART:WEND].sum())
                # 写阶段中痕量的"活跃程度"向量（平均痕量）
                hbar = o["spike_train"][WSTART:WEND]  # 用发放近似"哪段时间活跃"
                act = trace_mean_all(o["spike_train"], args.rho)
                if act.sum() > 0:
                    rate = act / (act.mean() + 1e-9)
                    if c != y:
                        w_read = np.where(mask_read, np.clip(w_read + args.lr * (y - c) * rate * 0.01, 0.0, 2.0), 0.0)
                        n_fb += 1
                    elif args.reward > 0:
                        w_read = np.where(mask_read, np.clip(w_read + args.reward * rate * 0.01, 0.0, 2.0), 0.0)
                        n_rw += 1
            w_read = np.where(mask_read, w_read * (1 - args.decay), 0.0)

        ex1, ae1, cs1 = predict(w_read, te)
        byy = {}
        for (a, b), c in zip(te, cs1):
            byy.setdefault(a + b, []).append(c)
        dist = " ".join(f"y{k}:{np.mean(v):.1f}" for k, v in sorted(byy.items()))
        h1 = hop_stats(net)
        s = (f"seed {seed}: 边 {e0}→{e1} 读{n_read}条 | 跳数 {h0[0]:.1f}→{h1[0]:.1f} 可达 {h0[1]:.2f}→{h1[1]:.2f} | 教前 exact={ex0:.2f} MAE={ae0:.2f} | "
             f"**教后 exact={ex1:.2f} MAE={ae1:.2f}** | 纠错 {n_fb} 奖励 {n_rw}")
        lines.append(s); lines.append("  端口计数均值 " + dist)
        print(s, flush=True); print("  端口计数均值 " + dist, flush=True)

    head = ["# 数学线 · v17 立体 3D 自组织网 + 短期记忆计数器 · 2026-12-26", "",
            f"- 用时 {time.time()-t0:.0f}s；脚本 `sim/math_v17_3d_depth.py`；rho={args.rho} lr={args.lr} "
            f"reward={args.reward} decay={args.decay} epochs={args.epochs} port_r={args.port_r} w_rec={args.w_rec}",
            "- **立体 3D**：z=1.0 立方体，输入在底 z=0、端口在顶 z=1，rec 只在 3D 近邻(rec_radius)内长——信号要多跳；",
            "- 输入 0..7（A 0..3 / B 4..7）；痕量 h←rho·h+a（无回灌）；写阶段 t=8..39 端口读 Σ w·h；exact=写阶段端口计数==a+b；",
            ""] + lines
    (out / "summary.md").write_text("\n".join(head) + "\n", encoding="utf-8")
    return 0


def trace_mean_all(tr, rho):
    """写阶段平均痕量向量（全部神经元，向量化）。"""
    h = np.zeros(tr.shape[1]); s = np.zeros(tr.shape[1])
    for t in range(tr.shape[0]):
        h = rho * h + tr[t]
        if t >= WSTART:
            s += h
    return s / (WEND - WSTART)


def _trace_mean(tr, rho, j):
    h = 0.0; s = 0.0
    for t in range(tr.shape[0]):
        h = rho * h + tr[t, j]
        if t >= WSTART:
            s += h
    return s / (WEND - WSTART)


if __name__ == "__main__":
    raise SystemExit(main())
