# -*- coding: utf-8 -*-
"""数学线 · v47「不借公式的自学习判决器」：判决、分修、生长全由网络经验学 · 2026-12-27

作者口径（06:34）：
  「我是想能不能这问题也靠他自己来，不用借别人这种东西了。这种开始学习起步的，
    我觉得判决器要更聪明一点就是他起步的时候要设置的重一点，看能不能这样做。
    或者说让他也学会怎么分这个修这些东西你看行不行？这样的话就不需要借用别人的路了。」

去借来的东西：不用 beta/sqrt(n) 的 UCB 公式、不用人为调的 beta 超参。
判决器只用三条大白话规则（全部基于真实收益记忆）：
  规则1【起步摸一遍】：同一类情境下，若还没找到有正收益的动作，把没试过的动作各试一次
         （这就是「起步重一点」：起步不轻率认定一条死路，把各种办法都摸一摸）；
  规则2【凭记忆选】：各动作的分 = 它在同类情境下拿到的真实收益均值（EMA），谁高选谁；
  规则3【没收获就换】：执行后真实收益 ≤0 → 该动作在本情境下冷却几段禁选，强制换别的。

「分修」也是学的：动作集合把练与各种修混在一起，由判决器按收益自行分派（不再写死 A 错修 A）：
  T  练一段读数（冻结结构）
  FA 修 A 输入投射（补未覆盖神经元） + 巩固
  FB 修 B 输入投射 + 巩固
  FAB 两侧都修 + 巩固
  FN 新增分工接触点（未覆盖神经元成群） + 巩固
  FG 补 1 个神经元（规模自发育） + 巩固
"""
from __future__ import annotations
import time
import numpy as np
import math_v34_grow_on_error as v34
import math_v46_growing_judge as v46

ACTIONS = ("T", "FA", "FB", "FAB", "FN", "FG")


def add_mem_neuron(net, w):
    rng = net.get("rng", np.random.default_rng(1))
    net["rng"] = rng
    net, p = net, net["_p"]
    net, p2 = v34.grow_one(net, p, np.zeros(net["n_neurons"]), rng)
    net["_p"] = p2
    w_new = np.concatenate([w, rng.normal(0, 0.02, 1)])
    return net, p2, w_new


def do_action(act, net, p, w, trn, seg_n):
    import random as _pyrandom
    _seed_step = net.get('_seg_counter', 0)
    net['_seg_counter'] = _seed_step + 1
    def run_seg(n):
        rng = np.random.default_rng(12345 + 97 * net.get('_seg_counter', 0))
        for _ in range(n):
            a, b = trn[int(rng.integers(0, len(trn)))]
            h4, h8 = v46.sim(net, a, b, p)
            for val, h in ((a, h4), (b, h8)):
                hc = h - h.mean()
                e = float(np.clip(val - float(np.dot(w, h)), -4, 4))
                w[:] = np.clip(w + 0.03 * e * hc / (np.linalg.norm(hc) + 1e-9), -2, 2)
    if act == "T":
        run_seg(seg_n)
        return net, p, w
    # 修的动作（只改结构）+ 小段巩固（让所有修动作成本一致：训练 seg_n//2 题）
    if act in ("FA", "FAB"):
        c0 = np.flatnonzero(net["site_group"] == 0)
        cov = (net["w_in"][:, c0] > 0).any(1)
        for i in np.flatnonzero(~cov)[:6]:
            net["w_in"][i, c0[0]] = 1.0
    if act in ("FB", "FAB"):
        c1 = np.flatnonzero(net["site_group"] == 1)
        cov = (net["w_in"][:, c1] > 0).any(1)
        for i in np.flatnonzero(~cov)[:6]:
            net["w_in"][i, c1[0]] = 1.0
    if act == "FN":
        ea, eb, _ = v46.score(net, p, w, trn)
        add_ok = v46.add_site(net, 0 if ea <= eb else 1)
    if act == "FG":
        rngg = net.setdefault("rng", np.random.default_rng(3))
        n_old = net["n_neurons"]
        pos_old = net["pos"]
        new_pos = np.clip(pos_old[int(rngg.integers(0, n_old))] + rngg.normal(0, 0.1, 3), 0.02, 0.98)
        pos2 = np.vstack([pos_old, new_pos[None, :]])
        M = net["w_in"].shape[1]
        win_row = np.zeros((1, M))
        d_in = np.linalg.norm(net["in_pos"] - new_pos[None, :], axis=1)
        win_row[0, d_in <= max(p.input_radius, 0.3)] = 1.0
        wr = net["w_rec"]
        wr2 = np.zeros((n_old + 1, n_old + 1)); wr2[:n_old, :n_old] = wr
        d_rec = np.linalg.norm(pos2 - new_pos[None, :], axis=1)
        for j in np.flatnonzero(d_rec <= 0.25):
            wr2[j, n_old] = p.w_rec; wr2[n_old, j] = p.w_rec
        net = dict(net); net["pos"] = pos2; net["w_in"] = np.vstack([net["w_in"], win_row])
        net["w_rec"] = wr2; net["n_neurons"] = n_old + 1
        from dataclasses import replace
        p = replace(p, n_neurons=n_old + 1)
        w = np.concatenate([w, rngg.normal(0, 0.02, 1)])
    run_seg(seg_n // 2)
    return net, p, w


def ctx_key(net, p, w, trn, last_gain, recent_fix):
    ea, eb, _ = v46.score(net, p, w, trn)
    return (1 if ea < 1.0 else 0, 1 if eb < 1.0 else 0)


def main(seed=0, n0=40, steps=50, seg_n=200, weak=True, hold=None, verbose=True):
    t0 = time.time()
    p, net = v46.build(seed, n0, weak=weak)
    net["rng"] = np.random.default_rng(seed + 777)
    w = np.random.default_rng(seed + 41).normal(0, 0.02, net["n_neurons"])
    trn = [ab for ab in v46.ALL if sum(ab) <= 3] if hold == "sum3" else v46.ALL
    mem = {}       # key -> {act: mean_gain}
    cnt = {}       # key -> {act: count}
    cd = {}        # key -> {act: cooldown_left}
    last_gain = 0.0; recent_fixes = []
    hist_act = []
    for st in range(steps):
        k = ctx_key(net, p, w, trn, last_gain, sum(recent_fixes[-4:]))
        m = mem.setdefault(k, {}); c = cnt.setdefault(k, {}); cds = cd.setdefault(k, {})
        for a in ACTIONS:
            cds[a] = max(0, cds.get(a, 0) - 1)
        # 规则1【起步摸一遍·硬规则】：本类情境下只要有没试过的动作，就先把它摸一遍（不受冷却限制）
        untried = [a for a in ACTIONS if c.get(a, 0) == 0]
        if untried:
            act = untried[0]
        else:
            # 规则2 + 规则3：全部摸过后，在冷却期外按记忆真实收益均值选（同分优先 T）
            avail = [a for a in ACTIONS if cds.get(a, 0) == 0] or list(ACTIONS)
            act = max(avail, key=lambda a: (round(m.get(a, 0.0), 4), 1 if a == "T" else 0))
        s_before = v46.score(net, p, w, trn)[2]
        net, p, w = do_action(act, net, p, w, trn, seg_n)
        s_after = v46.score(net, p, w, trn)[2]
        gain = s_after - s_before
        # 更新记忆
        c[act] = c.get(act, 0) + 1
        prev = m.get(act, 0.0)
        m[act] = 0.6 * prev + 0.4 * gain if c[act] > 1 else gain
        # 规则3：没收获就冷却（对纯 T 也适用：练到没收益就强制换修）
        if gain <= 0.0:
            cds[act] = 3
        last_gain = gain
        recent_fixes.append(0 if act == "T" else 1)
        hist_act.append(act)
        if verbose and (st % 10 == 9 or st == steps - 1):
            ea, eb, cs = v46.score(net, p, w, trn)
            print(f"seed{seed} 段{st+1:2d}: 最近10动作={hist_act[-10:]} 接触点={len(net['site_group'])} "
                  f"n={net['n_neurons']} | 训练 a/b/自解={ea:.2f}/{eb:.2f}/{cs:.2f}", flush=True)
    ea, eb, cs = v46.score(net, p, w, trn)
    _, _, cs_all = v46.score(net, p, w, v46.ALL)
    hp = [ab for ab in v46.ALL if sum(ab) >= 4]
    _, _, h_ex = v46.score(net, p, w, hp)
    from collections import Counter
    dist = dict(Counter(hist_act))
    print(f"seed{seed} weak={weak} hold={hold}: 动作分布={dist} 接触点={len(net['site_group'])} n={net['n_neurons']} | "
          f"训练集自解={cs:.2f} 全题自解={cs_all:.2f} 留出4-6自解={h_ex:.2f} | {time.time()-t0:.0f}s", flush=True)
    return dict(cs_all=cs_all, hold=h_ex, dist=dist, sites=len(net["site_group"]))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strong", action="store_true")
    ap.add_argument("--hold", default=None)
    ap.add_argument("--steps", type=int, default=50)
    a_ = ap.parse_args()
    main(seed=a_.seed, weak=not a_.strong, hold=a_.hold, steps=a_.steps)
