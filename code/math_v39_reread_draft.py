# -*- coding: utf-8 -*-
"""数学线 · v39「重读一遍题目 + 草稿」：作者方案忠实测试 · 2026-12-27

作者口径（02:16）：「你的方案可以，不过我还是想死心，看一下我的这个怎么样——
  让他重新读一遍题目加草稿去训练。先把我这跑了，然后拿数据打我脸，再继续吧。万一没打脸呢。」

忠实实现作者方案（不预设结论、不故意做废）：
  - 第一遍 E1：v37 口径，分段数准 a、b（工作区腾空）→ 短时记忆查长时表，写下草稿 (a_hat, b_hat)；
  - 第二遍 E2：复位网络状态，**重新读一遍题目 + 读草稿**——
      输入 x2 = 题目脉冲(A 0..a, B 4..4+b) + 草稿脉冲(A 8..8+a_hat, B 12..12+b_hat)，
      用独立读数权重 w_e2 读第二遍的痕迹（端口连续数，老师用真值端到端教 w_e2）；
  - 自洽信号 conflict = (E1 != E2)，冲突时按可学置信度仲裁；
  - 观察两通路错误是否还高度相关、自纠错能否抓到「共同错」。

若两遍共享同批神经元/几何导致错误仍高度相关 → 作者方案被打脸，转方案①（独立神经元子集）。
"""
from __future__ import annotations
import time
import numpy as np
import math_v8_loop_s1 as v8
import math_v34_grow_on_error as v34
import math_v32_count_sum as v32
import math_v36_memory_zones as v36

ALL = [(a, b) for a in range(4) for b in range(4)]
RHO = 0.93
T_A = 4
T_B = 8
T1 = 40          # 第一遍长度
T2 = 40          # 第二遍长度
T = T1 + T2


def make_reread_input(a, b, a_hat, b_hat):
    """第二遍输入：先重读题目(A 0..a, B 4..4+b)，再读草稿(A 8..8+a_hat, B 12..12+b_hat)。"""
    x = np.zeros((T2, 2))
    x[:a, 0] = 1.0
    x[4:4 + b, 1] = 1.0
    x[8:8 + a_hat, 0] = 1.0
    x[12:12 + b_hat, 1] = 1.0
    return x


def _run_stage(net, x, p, w_read, w_num=None, seg=False, t0=0):
    """跑一段脉冲动力学；seg=True 时按 T_A/T_B 分段腾空并用 w_num 读数，否则用 w_read 连续数。"""
    n = net["n_neurons"]
    w_in, w_rec = net["w_in"], net["w_rec"]
    ii, ji = np.nonzero(w_in); ir, jr = np.nonzero(w_rec)
    wi = w_in[ii, ji].astype(float); wr = w_rec[ir, jr].astype(float)
    rng = np.random.default_rng(int(p.dev_seed) + 1 + t0)
    Tn = x.shape[0]
    v = np.zeros(n); ad = np.zeros(n); h = np.zeros(n); h_seg = np.zeros(n); ap = np.zeros(n)
    pv = 0.0; adp = 0.0
    ps = np.zeros(Tn); hs = np.zeros((Tn, n)); ads = np.zeros(Tn)
    h4 = None; h8 = None; h_end = None
    for t in range(Tn):
        xt = x[t]
        gin = rng.random(len(ii)) < p.p_release
        grec = rng.random(len(ir)) < p.p_release
        drive = (np.bincount(ii[gin], weights=wi[gin] * xt[ji[gin]], minlength=n)
                 + np.bincount(jr[grec], weights=wr[grec] * ap[ir[grec]], minlength=n))
        fired = p.lam * v + drive >= p.theta + ad
        anew = fired.astype(float)
        v = np.where(fired, p.v_reset, p.lam * v + drive)
        ad = ad * p.ad_decay; ad[fired] += p.ad_inc
        ads[t] = ad.mean()
        ap = anew
        h = RHO * h + anew
        if seg:
            h_seg = RHO * h_seg + anew
            if t == T_A - 1:
                h4 = h_seg.copy(); h_seg[:] = 0.0; v[:] = 0.0; ad[:] = 0.0; ap[:] = 0.0
            if t == T_B - 1:
                h8 = h_seg.copy()
        hs[t] = h
        if t >= v32.W0:
            dp = float(np.dot(w_read, h))
            pv = p.lam * pv + dp
            fp = pv >= (p.port_theta + adp)
            ps[t] = float(fp)
            pv = 0.0 if fp else pv
            adp = adp * p.ad_decay + (p.ad_inc if fp else 0.0)
    return dict(ps=ps, hs=hs, h4=h4, h8=h8, h_end=h, c=int(ps[v32.W0:].sum()),
                S=float(ads[v32.W0:].mean()))


def sim_v39(net, a, b, p, w_num, w_e2, ltm=None):
    """第一遍 E1(分段查表) → 草稿 → 第二遍 E2(重读题目+草稿)。"""
    x1 = v8.make_input(a, b)
    o1 = _run_stage(net, x1, p, np.zeros(net["n_neurons"]), w_num=w_num, seg=True, t0=0)
    a_raw = float(np.dot(w_num, o1["h4"])); b_raw = float(np.dot(w_num, o1["h8"]))
    a_hat = int(np.clip(round(a_raw), 0, 3)); b_hat = int(np.clip(round(b_raw), 0, 3))
    key = f"{a_hat}+{b_hat}"
    E1 = int(ltm.mnemonics[key]) if (ltm is not None and key in ltm.mnemonics) else (a_hat + b_hat)
    # 第二遍：重读题目 + 草稿
    x2 = make_reread_input(a, b, a_hat, b_hat)
    o2 = _run_stage(net, x2, p, w_e2, seg=False, t0=T1)
    E2 = o2["c"]
    return dict(E1=E1, E2=E2, a_hat=a_hat, b_hat=b_hat, a_raw=a_raw, b_raw=b_raw,
                conflict=(E1 != E2), h4=o1["h4"], h8=o1["h8"], h2_end=o2["h_end"], S=o2["S"])


def ev(net, p, w_num, w_e2, ltm, pairs, trust=1.0):
    ex = 0; m = 0.0; agree = 0; both_wrong = 0; conflict_n = 0; conflict_ok = 0
    for a, b in pairs:
        o = sim_v39(net, a, b, p, w_num, w_e2, ltm)
        c = o["E1"] if (not o["conflict"] or trust >= 0.5) else o["E2"]
        ex += int(c == a + b); m += abs(c - (a + b))
        agree += int(not o["conflict"])
        e1w = (o["E1"] != a + b); e2w = (o["E2"] != a + b)
        both_wrong += int(e1w and e2w)
        if o["conflict"]:
            conflict_n += 1; conflict_ok += int(c == a + b)
    nn = max(1, len(pairs))
    return ex / nn, m / nn, agree / nn, both_wrong / nn, conflict_ok, conflict_n


def main(seed=0, n0=24, cycles=80, teach_n=20, solve_n=32, lr=0.02,
         brake_S=0.05, n_cap=400, verbose=True):
    t0 = time.time()
    p, net, _, _ = v34.build_init(seed, n0)
    n = net["n_neurons"]
    w_num = np.random.default_rng(seed + 41).normal(0, 0.02, n)
    w_e2 = np.random.default_rng(seed + 5).normal(0, 0.02, n)
    ltm = v36.LongTermMemory(n)
    grng = np.random.default_rng(seed + 7777)
    rng = np.random.default_rng(seed + 999)
    hard_pool = []; seen = set(); born = 0

    for cyc in range(cycles):
        # ---------- 扶：教第一遍数准 a、b + 教第二遍(重读题目+草稿)端到端出真值 ----------
        teach_list = []
        while len(teach_list) < teach_n and hard_pool:
            teach_list.append(hard_pool.pop(int(rng.integers(0, len(hard_pool)))))
        rest = [ab for ab in ALL if ab not in seen]
        rng.shuffle(rest); rest.sort(key=lambda ab: -(ab[0] + ab[1]))
        for ab in rest:
            if len(teach_list) >= teach_n: break
            teach_list.append(ab)
        while len(teach_list) < teach_n:
            teach_list.append(ALL[int(rng.integers(0, len(ALL)))])

        for a, b in teach_list:
            seen.add((a, b))
            o = sim_v39(net, a, b, p, w_num, w_e2, ltm)
            for val, h in ((a, o["h4"]), (b, o["h8"])):
                hc = h - h.mean()
                e = float(np.clip(val - float(np.dot(w_num, h)), -4, 4))
                w_num[:] = np.clip(w_num + lr * e * hc / (np.linalg.norm(hc) + 1e-9), -2, 2)
            # 教第二遍读数 w_e2 用真值（让 E2 学会结合「重读题目+草稿」）
            hc2 = o["h2_end"] - o["h2_end"].mean()
            e2 = float(np.clip((a + b) - o["E2"], -6, 6))
            w_e2[:] = np.clip(w_e2 + lr * e2 * hc2 / (np.linalg.norm(hc2) + 1e-9), -2, 2)

        # ---------- 放：自己解 + 冲突仲裁 ----------
        solve_list = [ALL[int(rng.integers(0, len(ALL)))] for _ in range(solve_n)]
        solve_err = 0; self_wrong = []
        for a, b in solve_list:
            o = sim_v39(net, a, b, p, w_num, w_e2, ltm)
            c = o["E1"] if not o["conflict"] else o["E2"]
            if c != a + b:
                solve_err += 1; self_wrong.append((a, b))
        hard_pool.extend(self_wrong)

        probe = sim_v39(net, *(self_wrong[0] if self_wrong else ALL[0]), p, w_num, w_e2, ltm)
        S = probe["S"]; brake = S >= brake_S
        if (not brake) and (solve_err / solve_n > 0.40) and net["n_neurons"] < n_cap:
            net, p = v34.grow_one(net, p, probe["h4"], grng)
            pad = grng.normal(0, 0.02, 1)
            w_num = np.concatenate([w_num, pad]); w_e2 = np.concatenate([w_e2, pad])
            born += 1

        if verbose and (cyc % 10 == 9 or cyc == cycles - 1):
            e, m, agr, bw, cok, cn = ev(net, p, w_num, w_e2, ltm, ALL)
            e1, _, _, _, _, _ = ev(net, p, w_num, w_e2, ltm, ALL, trust=1.0)  # 仅用 E1
            e2, _, _, _, _, _ = ev(net, p, w_num, w_e2, ltm, ALL, trust=0.0)  # 冲突信 E2
            print(f"seed{seed} 轮{cyc+1:3d}: n={net['n_neurons']}(+{born}) {'自刹' if brake else '补1'} "
                  f"| E1={e1:.2f} E2={e2:.2f} | 自洽率={agr:.2f} 共同错={bw:.2f} "
                  f"冲突{cn}题 仲裁对={cok}/{cn} | 自解={1-solve_err/solve_n:.2f} 仲裁exact={e:.2f} | {time.time()-t0:.0f}s",
                  flush=True)
    return dict(seed=seed, net=net, p=p, w_num=w_num, w_e2=w_e2, ltm=ltm, born=born)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n0", type=int, default=24)
    ap.add_argument("--cycles", type=int, default=80)
    ap.add_argument("--lr", type=float, default=0.02)
    a_ = ap.parse_args()
    main(seed=a_.seed, n0=a_.n0, cycles=a_.cycles, lr=a_.lr)
