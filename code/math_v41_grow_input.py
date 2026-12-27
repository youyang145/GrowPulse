# -*- coding: utf-8 -*-
"""数学线 · v41「输入投射自生长：按错误拓宽输入通道」· 2026-12-27

探针病根（seed1）：B 输入只 4 条入边/约 2 神经元，发两波后适应 ad 升高，第 3 个输入脉冲推不动
→ b=3 与 b=2 实际发放完全相同（4 个），信息在网络入口就丢（Ridge 最小二乘也只能读 12/16，非老师问题）。
v41：自组织生长扩展到「输入侧」——数 a 错就补 A 的输入入边、数 b 错就补 B 的输入入边
（按同一套 R3 几何候选、同一 w_input，不预设连谁），把过窄的输入通道自己拓宽。
其余完全沿用 v37（学会用表 + 三区分工 + 自刹）。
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
T_A = 4          # A 段末读数时刻
T_B = 8          # B 段末读数时刻


def grow_input(net, p, col, k, rng):
    """补该输入纤维的入边（候选 = 几何感受野内尚未接通的神经元），拓宽输入通道。"""
    n = net["n_neurons"]
    d = np.linalg.norm(net["pos"] - net["in_pos"][col], axis=1)
    cand = (net["w_in"][:, col] == 0) & (d <= max(p.input_radius, 0.30))
    idx = np.flatnonzero(cand)
    if idx.size == 0:
        idx = np.flatnonzero(net["w_in"][:, col] == 0)
    if idx.size == 0:
        return 0
    pick = rng.choice(idx, size=min(k, idx.size), replace=False)
    net["w_in"][pick, col] = p.w_input
    return int(min(k, idx.size))


def sim_v37(net, a, b, p, w_num, ltm=None, wm=None, use_table=True):
    """两段各数准一个数（工作区每段腾空）→ 短时记忆调度查长时通用表。"""
    n = net["n_neurons"]
    w_in, w_rec = net["w_in"], net["w_rec"]
    ii, ji = np.nonzero(w_in); ir, jr = np.nonzero(w_rec)
    wi = w_in[ii, ji].astype(float); wr = w_rec[ir, jr].astype(float)
    rng = np.random.default_rng(int(p.dev_seed) + 1)
    x = v8.make_input(a, b)
    v = np.zeros(n); ad = np.zeros(n); h = np.zeros(n); ap = np.zeros(n)
    ads = np.zeros(v32.T)
    h4 = None; h8 = None
    if wm is not None:
        wm.scratch = []
        wm.advance(0, "调用长时·输入概念A")
    for t in range(v32.T):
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
        if t == T_A - 1:
            h4 = h.copy()
            if wm is not None:
                wm.advance(T_A, "草稿本记下 A 段的数；腾空工作区")
            # 腾空工作区：痕迹 + 膜电位 + 适应一起复位，B 段与 A 段对称、不带 A 残留
            h[:] = 0.0; v[:] = 0.0; ad[:] = 0.0; ap[:] = 0.0
        if t == T_B - 1:
            h8 = h.copy()
            if wm is not None:
                wm.advance(T_B, "草稿本记下 B 段的数")
    a_raw = float(np.dot(w_num, h4)); b_raw = float(np.dot(w_num, h8))
    a_hat = int(np.clip(round(a_raw), 0, 3)); b_hat = int(np.clip(round(b_raw), 0, 3))
    key = f"{a_hat}+{b_hat}"
    used_table = False
    if use_table and ltm is not None and key in ltm.mnemonics:
        c = int(ltm.mnemonics[key]); used_table = True
    else:
        c = a_hat + b_hat   # 不查表：把数出的两个数自己相加
    if wm is not None:
        wm.advance(v32.T, "查长时·加法口诀表" if used_table else "自己把两数相加",
                   scratch_val=round(a_raw + b_raw, 2))
    S = float(ads[T_A:T_B].mean())   # 自抑制压力（输入期适应均值，刹车信号）
    return dict(c=c, a_raw=a_raw, b_raw=b_raw, a_hat=a_hat, b_hat=b_hat,
                used_table=used_table, h4=h4, h8=h8, S=S, wm=wm)


def ev(net, p, w_num, ltm, pairs, use_table=True):
    ex = 0; m = 0.0; by = {s: [] for s in range(7)}; tbl = 0
    for a, b in pairs:
        o = sim_v37(net, a, b, p, w_num, ltm, use_table=use_table)
        ex += int(o["c"] == a + b); m += abs(o["c"] - (a + b))
        by[a + b].append(o["c"]); tbl += int(o["used_table"])
    nn = max(1, len(pairs))
    return ex / nn, m / nn, {s: round(float(np.mean(by[s])), 2) for s in range(7) if by[s]}, tbl / nn


def main(seed=0, n0=24, cycles=80, teach_n=20, solve_n=32, lr=0.02,
         brake_S=0.05, n_cap=400, hold=None, no_table=False, gamma=1.0, k_new_in=2, train_set=None, verbose=True):
    t0 = time.time()
    p, net, _, _ = v34.build_init(seed, n0)
    w_num = np.random.default_rng(seed + 41).normal(0, 0.02, net["n_neurons"])
    ltm = v36.LongTermMemory(net["n_neurons"])
    wm = v36.WorkingMemory()
    grng = np.random.default_rng(seed + 7777)
    rng = np.random.default_rng(seed + 999)
    hard_pool = []; seen = set(); born = 0

    for cyc in range(cycles):
        # ---------- 扶：老师主动造难例，教「把 a、b 分别数准」 ----------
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

        if hold == "sum3":   # 训练只给 a+b<=3（留出组合真考验）
            teach_list = [ab for ab in teach_list if sum(ab) <= 3] or [(0, 0)]
        if train_set is not None:   # 自定义训练集合（如只含 0/1 数字）
            teach_list = [ab for ab in train_set] if len(teach_list) else list(train_set)

        for a, b in teach_list:
            seen.add((a, b))
            o = sim_v37(net, a, b, p, w_num, ltm, wm, use_table=False)
            # 输入投射自生长：哪一端数错，就拓宽哪一端输入（自组织）
            for val, h, col in ((a, o["h4"], 0), (b, o["h8"], 1)):
                if int(np.clip(round(float(np.dot(w_num, h))), 0, 3)) != val:
                    grow_input(net, p, col, k_new_in, rng)
            # 有符号三因子 × 各自时刻的痕迹，教 a、b 分别数准（同一套 w_num）
            for val, h in ((a, o["h4"]), (b, o["h8"])):
                hc = h - gamma * h.mean()
                e = float(np.clip(val - float(np.dot(w_num, h)), -4, 4))
                w_num[:] = np.clip(w_num + lr * e * hc / (np.linalg.norm(hc) + 1e-9), -2, 2)

        # ---------- 放：撤老师，学生自己数 a、b → 短时记忆调度查长时表 ----------
        solve_list = [ALL[int(rng.integers(0, len(ALL)))] for _ in range(solve_n)]
        solve_err = 0; self_wrong = []
        for a, b in solve_list:
            o = sim_v37(net, a, b, p, w_num, ltm, wm, use_table=not no_table)
            if o["c"] != a + b:
                solve_err += 1
                self_wrong.append((a, b))
        hard_pool.extend(self_wrong)
        solve_acc = 1 - solve_err / solve_n

        # ---------- 自己刹（自抑制负反馈）----------
        probe = sim_v37(net, *(self_wrong[0] if self_wrong else ALL[0]), p, w_num, ltm)
        S = probe["S"]; brake = S >= brake_S
        if (not brake) and (solve_err / solve_n > 0.40) and net["n_neurons"] < n_cap:
            net, p = v34.grow_one(net, p, probe["h4"], grng)
            w_num = np.concatenate([w_num, grng.normal(0, 0.02, 1)])
            born += 1

        if verbose and (cyc % 10 == 9 or cyc == cycles - 1):
            e, m, d, tr = ev(net, p, w_num, ltm, ALL, use_table=not no_table)
            hc_e, _, _, _ = ev(net, p, w_num, ltm,
                               [ab for ab in ALL if sum(ab) >= 4], use_table=not no_table)
            es, _, _, _ = ev(net, p, w_num, ltm, ALL, use_table=False)
            na = sum(1 for a, b in ALL
                     if int(np.clip(round(float(np.dot(w_num, sim_v37(net, a, b, p, w_num, ltm, use_table=False)["h4"]))), 0, 3)) == a)
            nb = sum(1 for a, b in ALL
                     if int(np.clip(round(float(np.dot(w_num, sim_v37(net, a, b, p, w_num, ltm, use_table=False)["h8"]))), 0, 3)) == b)
            print(f"seed{seed} 轮{cyc+1:3d}: n={net['n_neurons']}(+{born}) 自抑S={S:.3f} "
                  f"{'自刹' if brake else '补1'} | 数a/b={na}/16,{nb}/16 用表率={tr:.2f} 自解={solve_acc:.2f} "
                  f"| 用表exact={e:.2f} 留和4-6={hc_e:.2f} | 不用表(自加)exact={es:.2f} c(s)={d} | {time.time()-t0:.0f}s",
                  flush=True)
    return dict(seed=seed, net=net, p=p, w_num=w_num, ltm=ltm, born=born)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n0", type=int, default=24)
    ap.add_argument("--cycles", type=int, default=80)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--brake-S", type=float, default=0.05)
    ap.add_argument("--hold", default=None)
    ap.add_argument("--no-table", action="store_true")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--k-new-in", type=int, default=2)
    a_ = ap.parse_args()
    main(seed=a_.seed, n0=a_.n0, cycles=a_.cycles, lr=a_.lr,
         brake_S=a_.brake_S, hold=a_.hold, no_table=a_.no_table, gamma=a_.gamma, k_new_in=a_.k_new_in)
