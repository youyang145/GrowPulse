# -*- coding: utf-8 -*-
"""数学线 · v8 循环脉冲（loop pulse）· S1：a+b 用一个槽的脉冲个数写出来（2026-12-26 23:0x）

作者 22:46：「或者我们搞一个循环脉冲，那意思说让他直到完成任务为止才活性降低，
            或者说不怎么输出，因为我们人也不可能马上睡觉，什么时候就死机了吧」

本脚本把「循环脉冲」做成可跑的规定：
  1. **循环脉冲**：每一步发放结束后，全群发放的平均值进一个"循环脉冲池" g（g ← rho·g + mean(a)），
     下一步以 w_loop·g 回灌给所有神经元 —— 即脉冲在环里转、不立刻消失；
  2. **直到完成任务才降**：--done {none,slot,target}
       none  : 循环一直开（基线）；
       slot  : 槽走完（t≥SLOT_START+W）才关循环 → 关后活性自然掉（"任务时间到了才睡"）；
       target: 槽内端口计数到达目标 y 就关循环（"写够了就停"——完成信号用老师/目标）；
  3. **稳态**：沿用自适应阈值（ad_inc/ad_decay），循环不把它推到全饱和（会形成 发放→阈值抬高→压住→衰减→再发放 的脉动）。
  4. 任务 S1：a、b∈0..3；**输入分段**（顺序存在）：A 段 0..3 放 a 个脉冲（前 a 步），B 段 4..7 放 b 个脉冲（前 b 步）；
     槽 = 10..19（W=10，能写 0..9），**单端口**，槽内端口脉冲个数 = 符号；目标 = a+b（0..6）；主指标 exact match。
  5. 老师（同 v7 口径）：只错才教、归一化小步、每轮 w_out *= (1−decay)。
  6. 另报：每步发放数（看活性有没有"到任务完才降"）、端口 2 条以上边、逐槽计数随 a+b 的均值。

用法：
  python3 -X utf8 sim/math_v8_loop_s1.py --out ../结果/数学v8_循环脉冲S1_2026-12-26
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

import visual3d_full as vf
from visual3d import sample_positions
from serial_output import slot_counts

K = 2
T = 40
SLOT_START, W = 10, 20          # 槽：10..29，长 20 步（算上端口稳态恢复，够写 0..9）


@dataclass(frozen=True)
class LoopParams:
    use_loop: bool = True
    kind: str = "self"         # "pool"=全群平均进一个池子（全或无声 ign 开关）; "self"=每个神经元自己的脉冲绕回自己（局部回声）
    w_loop: float = 0.50       # 循环脉冲回灌增益
    rho_loop: float = 0.90     # 循环每步衰减（.9 → 一个脉冲在环里转 ~10 步）
    tonic: float = 0.0         # 「静默维持」基线活性（每步给所有神经元一点固定驱动）


def build_v8(seed: int, p: vf.FullParams, port_r: float = 0.55):
    """同 v7 的 3D 几何生长（2 条输入纤维 + 递归 + 1 个端口），只把端口接收半径放宽（让端口多几条边）。"""
    rng = np.random.default_rng(int(seed) + 777)
    n = p.n_neurons
    pos = sample_positions(seed, n, p.z_extent)
    in_pos = np.column_stack([rng.random((K, 2)), rng.random(K) * p.z_extent])
    d_in = np.linalg.norm(pos[:, None, :] - in_pos[None, :, :], axis=2)
    cand = d_in <= max(p.input_radius, 0.30)
    p_step = p.p_try_in * vf.compat_prob(p, p.compat_out)
    formed = np.zeros((n, K), dtype=bool)
    for _ in range(int(p.t_dev)):
        formed |= (rng.random((n, K)) < p_step) & cand & ~formed

    d_rec = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    np.fill_diagonal(d_rec, np.inf)
    p_step_rec = p.p_try_rec * vf.compat_prob(p, p.compat_mid) * np.exp(-(d_rec / p.rec_radius) ** 2)
    rec = np.zeros((n, n), dtype=bool)
    for _ in range(int(p.t_dev)):
        rec |= (rng.random((n, n)) < p_step_rec) & ~rec

    import visual3d_grow as vg
    ports = vg.port_positions(p)
    d_port = np.linalg.norm(pos[:, None, :] - ports[None, :, :], axis=2)
    # 端口半径放宽（v7 是 .32）→ 端口能接到更多神经元（否则只剩 2 条边，写不准数）
    p_step_out = p.p_try_out * vf.compat_prob(p, p.compat_out) * np.exp(-(d_port / port_r) ** 2)
    fo = np.zeros((n, 1), dtype=bool)
    for _ in range(int(p.t_dev)):
        fo |= (rng.random((n, 1)) < p_step_out) & ~fo
    return {"pos": pos, "in_pos": in_pos, "w_in": p.w_input * formed,
            "w_rec": p.w_rec * rec, "w_out": float(p.w_out) * fo,
            "n_neurons": n, "t_dev": int(p.t_dev), "form": "math-v8-loop"}


def make_input(a: int, b: int) -> np.ndarray:
    """分段（顺序在）：A 段 0..3 发 a 个（前 a 步发）、B 段 4..7 发 b 个（前 b 步发）；之后无输入。"""
    x = np.zeros((T, K), dtype=float)
    x[0:a, 0] = 1.0
    x[4:4 + b, 1] = 1.0
    return x


def simulate_v8(net: dict, x: np.ndarray, p: vf.FullParams, lp: LoopParams,
                learn: bool = False, use=None, done_at: int | None = None,
                stop_after: int | None = None):
    """v0.3 规则 + 循环脉冲池 + 可选"完成才停"。

    done_at: 槽内端口累计脉冲数达到它 → 循环清零、停止回灌（"写够了就停"）；None = 不停。
    stop_after: 到这个时间步之后关循环（"槽/任务时间到了才关"）；None = 不按时间关。
    返回 dict：spike_train (T,n)、port_spikes (T,1)、per-step counts、done_step（第几步关的循环）。
    """
    Tn = x.shape[0]
    n = p.n_neurons
    w_in, w_rec, w_out = net["w_in"].copy(), net["w_rec"].copy(), net["w_out"].copy()
    ii, ji = np.nonzero(w_in)
    ir, jr = np.nonzero(w_rec)
    io, jo = np.nonzero(w_out)
    wi_v = w_in[ii, ji].astype(float)
    wr_v = w_rec[ir, jr].astype(float)
    wo_v = w_out[io, jo].astype(float)
    use_in = np.zeros(len(ii)) if use is None else use[0]
    use_rec = np.zeros(len(ir)) if use is None else use[1]
    use_out = np.zeros(len(io)) if use is None else use[2]
    rng = np.random.default_rng(int(p.dev_seed) + 1)

    v = np.zeros(n); ad = np.zeros(n); g = 0.0; h = np.zeros(n)
    port_v = 0.0; adp = np.zeros(1)
    tr = np.zeros((Tn, n)); ps = np.zeros((Tn, 1))
    done_step = -1
    slot_fired = 0
    a_prev = np.zeros(n)
    for t in range(Tn):
        xt = x[t].astype(float)
        gin = rng.random(len(ii)) < p.p_release
        grec = rng.random(len(ir)) < p.p_release
        drive = (np.bincount(ii[gin], weights=wi_v[gin] * xt[ji[gin]], minlength=n)
                 + np.bincount(jr[grec], weights=wr_v[grec] * a_prev[ir[grec]], minlength=n))
        if lp.tonic > 0:
            drive = drive + lp.tonic
        loop_on = lp.use_loop and done_step < 0 and (stop_after is None or t < stop_after)
        if loop_on:
            drive = drive + lp.w_loop * (g if lp.kind == "pool" else h)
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

        # 端口（一条 LIF，阈值同神经元）
        dp = np.bincount(jo, weights=wo_v * anew[io], minlength=1)[0]
        port_v = p.lam * port_v + dp
        fp = port_v >= (p.port_theta + adp[0])
        ps[t, 0] = float(fp)
        port_v = 0.0 if fp else port_v
        adp = adp * p.ad_decay + (p.ad_inc if fp else 0.0)
        if learn and len(io):
            used_out = (anew[io] > 0) & bool(fp)
            wo_v[used_out] = np.minimum(p.w_max, wo_v[used_out] + p.eta)
            use_out += used_out
        if fp and t >= SLOT_START:
            slot_fired += 1
            if done_at is not None and slot_fired >= done_at and done_step < 0:
                done_step = t

        a_prev = anew
        if loop_on:
            g = lp.rho_loop * g + anew.mean()
            h = lp.rho_loop * h + anew
        else:
            g = 0.0; h[:] = 0.0

    net2 = dict(net)
    if learn:
        w_in2 = np.zeros_like(w_in); w_rec2 = np.zeros_like(w_rec); w_out2 = np.zeros_like(w_out)
        w_in2[ii, ji] = wi_v; w_rec2[ir, jr] = wr_v; w_out2[io, jo] = wo_v
        net2.update(w_in=w_in2, w_rec=w_rec2, w_out=w_out2)
    return {"spike_train": tr, "port_spikes": ps, "counts": tr.sum(1), "n_fired": tr.sum(),
            "done_step": done_step, "use": (use_in, use_rec, use_out) if learn else None,
            "net": net2 if learn else net}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1]
                                          / "结果" / "数学v8_循环脉冲S1_2026-12-26"))
    ap.add_argument("--w-loop", type=float, default=0.50)
    ap.add_argument("--rho", type=float, default=0.90)
    ap.add_argument("--kind", default="self", choices=["self", "pool"])
    ap.add_argument("--w-input", type=float, default=0.45)
    ap.add_argument("--ad-inc", type=float, default=0.50)
    ap.add_argument("--ad-decay", type=float, default=0.90)
    ap.add_argument("--tonic", type=float, default=0.0)
    ap.add_argument("--port-r", type=float, default=0.55)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--reward", type=float, default=0.0)   # 老师奖励（多巴胺）：答对时对槽内活跃的 w_out 加 reward·rate
    ap.add_argument("--decay", type=float, default=0.02)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--done", default="slot", choices=["none", "slot", "target"])
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = vf.FullParams(n_neurons=48, n_ports=1, w_input=args.w_input, w_out=0.6,
                      ad_inc=args.ad_inc, ad_decay=args.ad_decay)

    rng = np.random.default_rng(11)
    def trial_set(nn):
        return [(int(rng.integers(0, 4)), int(rng.integers(0, 4))) for _ in range(nn)]
    dev, trn, te = trial_set(300), trial_set(400), trial_set(200)

    lines = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        lp = LoopParams(use_loop=True, kind=args.kind, w_loop=args.w_loop, rho_loop=args.rho, tonic=args.tonic)
        net = build_v8(seed, p, port_r=args.port_r)
        e0 = (int((net["w_in"] > 0).sum()), int((net["w_rec"] > 0).sum()), int((net["w_out"] > 0).sum()))
        # 发育：喂 dev（学习 R5 / use），然后 R4 剪
        use = (np.zeros(e0[0]), np.zeros(e0[1]), np.zeros(e0[2]))
        for k, (a, b) in enumerate(dev):
            o = simulate_v8(net, make_input(a, b), p, lp, learn=True, use=use)
            net = o["net"]; use = o["use"]
        net = vf.prune_full(net, use, p)
        e1 = (int((net["w_in"] > 0).sum()), int((net["w_rec"] > 0).sum()), int((net["w_out"] > 0).sum()))
        mask_out = net["w_out"][:, 0] > 0          # R4 之后留下来的端口边（只调这些，不把剪掉的边又接回来）

        def done_of(y):
            """返回 (done_at, stop_after)。"""
            if args.done == "target":
                return y, None
            if args.done == "slot":
                return None, SLOT_START + W
            return None, None

        def predict(net, pairs, seed_base=555):
            ex = 0; ae = 0.0; cs = []; act = np.zeros(T)
            for i, (a, b) in enumerate(pairs):
                o = simulate_v8(net, make_input(a, b), p, lp, done_at=done_of(a + b)[0], stop_after=done_of(a + b)[1])
                c = slot_counts(o["port_spikes"], start=SLOT_START, w=W, s=1)[0]
                cs.append(c); ex += int(c == a + b); ae += abs(c - (a + b)); act += o["counts"]
            return ex / len(pairs), ae / len(pairs), np.array(cs), act / len(pairs)

        ex0, ae0, _, act0 = predict(net, te)

        n_fb = 0; n_rw = 0
        for ep in range(args.epochs):
            for t in np.random.default_rng(ep).permutation(len(trn)):
                a, b = trn[t]; y = a + b
                o = simulate_v8(net, make_input(a, b), p, lp, done_at=done_of(y)[0], stop_after=done_of(y)[1])
                c = slot_counts(o["port_spikes"], start=SLOT_START, w=W, s=1)[0]
                if c != y:
                    sc = o["spike_train"][SLOT_START:SLOT_START + W].sum(0).astype(float)
                    if sc.sum() > 0:
                        rate = sc / (sc.mean() + 1e-9)
                        # 端口前级基数是"槽内平均发放"，不是逐条边的计数：用 rate 归一化
                        w = np.clip(net["w_out"][:, 0] + args.lr * (y - c) * rate, 0.0, 1.0)
                        net["w_out"][:, 0] = np.where(mask_out, w, 0.0)
                        n_fb += 1
                elif args.reward > 0:
                    # 老师「对了给奖励」（多巴胺·通路级）：只加强这道题槽内当时活跃的端口前级
                    sc = o["spike_train"][SLOT_START:SLOT_START + W].sum(0).astype(float)
                    if sc.sum() > 0:
                        rate = sc / (sc.mean() + 1e-9)
                        w = np.clip(net["w_out"][:, 0] + args.reward * rate, 0.0, 1.0)
                        net["w_out"][:, 0] = np.where(mask_out, w, 0.0)
                        n_rw += 1
            net["w_out"][:, 0] = np.where(mask_out, net["w_out"][:, 0] * (1 - args.decay), 0.0)
        ex1, ae1, cs1, act1 = predict(net, te)
        s = (f"seed {seed}: 边 {e0}→{e1} | 教前 exact={ex0:.2f} MAE={ae0:.2f} | "
             f"**教后 exact={ex1:.2f} MAE={ae1:.2f}** | 纠错 {n_fb} 奖励 {n_rw}")
        act_line = "  活性(步): " + " ".join(f"{v:.0f}" for v in act1)
        lines.append(s); lines.append(act_line)
        print(s, flush=True); print(act_line, flush=True)

    head = ["# 数学线 · v8 循环脉冲 + S1（单端口 1 槽 10 步 → a+b）· 2026-12-26", "",
            f"- 用时 {time.time()-t0:.0f}s；脚本 `sim/math_v8_loop_s1.py`；port_r={args.port_r} kind={args.kind} w_loop={args.w_loop} rho={args.rho} w_input={args.w_input} "
            f"lr={args.lr} decay={args.decay} epochs={args.epochs} done={args.done}",
            "- 输入分段：A 段 0..3（a 个脉冲）、B 段 4..7（b 个脉冲）；槽 10..29（W=20）；T=40；单端口；计数 → 符号；exact match。",
            "", "## 结果", ""] + lines + ["", "## 看什么", "",
            "- 活性（步）串：0..7 输入、8..19 无输入——循环脉冲有没有把活性顶到任务完才降；",
            "- 教后 exact（整串对 = 槽计数 == a+b）。"]
    (out / "summary.md").write_text("\n".join(head) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
