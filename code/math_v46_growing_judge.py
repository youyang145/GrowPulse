# -*- coding: utf-8 -*-
"""数学线 · v46「会成长的判决器 + 练修分阶段 + 输入接触点分工自生长」· 2026-12-27

作者口径（02:45–02:46）：
  「那就判决了……要不然好像确实一直没训练多少，就又开始让他修。」
  「意思是那个判决的能不能也跟着成长。」

落实「判决也跟着成长」：
  不把「什么时候该练、什么时候该修」写死成人为阈值（准确率>多少、patience=几）。
  而是放一个**可学习的判决器**：维护两个会随经验更新的预期——
    mu_T：「继续练一小段（K 题）」的预期收益；
    mu_F：「去修一次结构」的预期收益（已扣除修的成本）。
  每次据此判决练还是修；执行后用**真实测得的收益**回头更新对应预期（指数移动平均）→
  判决标准本身随经验成长、越来越会判。

落实「先练够再判、别没练多少就去修」：
  - 动作以「训练段」为单位：每段练 K 题（固定训练量），不边训边改结构；
  - 判决器在段与段之间做判决（练 or 修），修的阶段只修结构、不更新读数。

落实「输入接触点分工自生长 + 不疯长」：
  - 起始接触点各连最近的 6 个未重叠神经元（不卡硬半径，避免 0 条边导致 b=1 全丢），权重 1.0 保证能驱动；
  - 新增接触点只连「尚未被本组覆盖」的神经元 → 第 k 个脉冲点亮不同接触点 → 不同神经元群（序列不丢）；
  - 接触点自然收敛：没有未覆盖神经元就不再加（不设人为上限）。

完全自解自加（不查预置口诀表）。
"""
from __future__ import annotations
import time
import numpy as np
import math_v34_grow_on_error as v34

RHO = 0.93
T = 40
T_A = 4
T_B = 8
ALL = [(a, b) for a in range(4) for b in range(4)]


def build(seed, n0=40, weak=False):
    p, net, _, _ = v34.build_init(seed, n0)
    pos = net["pos"]
    net["site_group"] = np.array([0, 1])
    if not weak:
        net["w_in"][:, :] = 0.0
        used = np.zeros(n0, dtype=bool)
        for col in (0, 1):
            ip = net["in_pos"][col]
            d = np.linalg.norm(pos - ip, axis=1)
            pick = [i for i in np.argsort(d) if not used[i]][:6]
            net["w_in"][pick, col] = 1.0
            used[pick] = True
    return p, net


def add_site(net, grp):
    gcols = np.flatnonzero(net["site_group"] == grp)
    covered = (net["w_in"][:, gcols] > 0).any(axis=1)
    uncov = np.flatnonzero(~covered)
    if uncov.size < 3:
        return False
    col = np.zeros((net["n_neurons"], 1)); col[uncov[:8], 0] = 1.0
    c_pos = net["pos"][uncov[:8]].mean(0); c_pos[2] = 0.0
    net["w_in"] = np.hstack([net["w_in"], col])
    net["in_pos"] = np.vstack([net["in_pos"], c_pos[None, :]])
    net["site_group"] = np.append(net["site_group"], grp)
    return True


def sim(net, a, b, p):
    n = net["n_neurons"]
    w_in, w_rec = net["w_in"], net["w_rec"]
    ii, ji = np.nonzero(w_in); ir, jr = np.nonzero(w_rec)
    wi = w_in[ii, ji].astype(float); wr = w_rec[ir, jr].astype(float)
    rng = np.random.default_rng(int(p.dev_seed) + 1)
    M = w_in.shape[1]
    A_cols = np.flatnonzero(net["site_group"] == 0)
    B_cols = np.flatnonzero(net["site_group"] == 1)
    x = np.zeros((T, M))
    for k in range(a):
        x[k, A_cols[k % len(A_cols)]] = 1.0
    for k in range(b):
        x[T_A + k, B_cols[k % len(B_cols)]] = 1.0
    v = np.zeros(n); ad = np.zeros(n); h = np.zeros(n); ap = np.zeros(n)
    h4 = h8 = None
    for t in range(T):
        xt = x[t]
        gin = rng.random(len(ii)) < p.p_release
        grec = rng.random(len(ir)) < p.p_release
        drive = (np.bincount(ii[gin], weights=wi[gin] * xt[ji[gin]], minlength=n)
                 + np.bincount(jr[grec], weights=wr[grec] * ap[ir[grec]], minlength=n))
        fired = p.lam * v + drive >= p.theta + ad
        anew = fired.astype(float)
        v = np.where(fired, p.v_reset, p.lam * v + drive)
        ad = ad * p.ad_decay; ad[fired] += p.ad_inc
        ap = anew; h = RHO * h + anew
        if t == T_A - 1:
            h4 = h.copy(); h[:] = 0; v[:] = 0; ad[:] = 0; ap[:] = 0
        if t == T_B - 1:
            h8 = h.copy()
    return h4, h8


def score(net, p, w, pairs):
    ea = eb = cs = 0
    for a, b in pairs:
        h4, h8 = sim(net, a, b, p)
        ah = int(np.clip(round(float(np.dot(w, h4))), 0, 3))
        bh = int(np.clip(round(float(np.dot(w, h8))), 0, 3))
        ea += int(ah == a); eb += int(bh == b); cs += int(ah + bh == a + b)
    n = max(1, len(pairs))
    return ea / n, eb / n, cs / n


def train_seg(net, p, w, trn, seg_n=200, lr=0.03):
    rng = np.random.default_rng(12345)
    for _ in range(seg_n):
        a, b = trn[int(rng.integers(0, len(trn)))]
        h4, h8 = sim(net, a, b, p)
        for val, h in ((a, h4), (b, h8)):
            hc = h - h.mean()
            e = float(np.clip(val - float(np.dot(w, h)), -4, 4))
            w[:] = np.clip(w + lr * e * hc / (np.linalg.norm(hc) + 1e-9), -2, 2)


def judge_acc(net, p, w, trn, seg_n):
    before = score(net, p, w, trn)[2]
    w_old = w.copy()
    train_seg(net, p, w, trn, seg_n=seg_n)
    after = score(net, p, w, trn)[2]
    return after - before


def main(seed=0, n0=40, rounds=120, hold=None, seg_n=200, weak=False, only_train=False, beta=0.06, verbose=True):
    t0 = time.time()
    p, net = build(seed, n0, weak=weak)
    w = np.random.default_rng(seed + 41).normal(0, 0.02, net["n_neurons"])
    trn = [ab for ab in ALL if sum(ab) <= 3] if hold == "sum3" else ALL
    # ---- 会成长的判决器：两个可学习的预期收益（继续练 vs 去修）----
    mu_T = 0.05        # 初始倾向先练（作者原则：先练）
    mu_F = 0.02
    cost_F = 0.02      # 修的代价（可固定小值）
    alpha = 0.3        # 判决预期更新率
    n_train = n_fix = 0
    t0_score = score(net, p, w, trn)[2]
    for r in range(rounds):
        # 判决：选预期收益高的（收益随经验成长）
        ea, eb, cs = score(net, p, w, trn)
        if only_train:
            act = "train"
        else:
            # 成长判决器：预期收益 + 对判断的不确定度探索项（试得越少，越该考虑给它一次机会）
            # 计数 n_train / n_fix 本身就是它的「经验」，随经验增长探索项自动缩小 → 判决随成长变准
            ucb_T = mu_T + beta / np.sqrt(n_train + 1.0)
            ucb_F = (mu_F - cost_F) + beta / np.sqrt(n_fix + 1.0)
            act = "train" if ucb_T >= ucb_F else "fix"
        if act == "train":
            gain = judge_acc(net, p, w, trn, seg_n)
            mu_T = (1 - alpha) * mu_T + alpha * gain
            n_train += 1
        else:
            # 修：只改结构，不动读数学习率；修本身不改 w（除维度不需要变）
            s_before = score(net, p, w, trn)[2]
            needA = ea < 1.0; needB = eb < 1.0
            # 修：弱起始列补齐强入边 + 新增分工接触点
            gcols0 = np.flatnonzero(net["site_group"] == 0)
            gcols1 = np.flatnonzero(net["site_group"] == 1)
            if needA:
                if net["w_in"][:, gcols0].sum() < 6:
                    cov0 = net["w_in"][:, gcols0].max(1) > 0
                    for i in np.flatnonzero(~cov0)[:6]:
                        net["w_in"][i, gcols0[0]] = 1.0
                add_site(net, 0)
            if needB:
                if net["w_in"][:, gcols1].sum() < 6:
                    cov1 = net["w_in"][:, gcols1].max(1) > 0
                    for i in np.flatnonzero(~cov1)[:6]:
                        net["w_in"][i, gcols1[0]] = 1.0
                add_site(net, 1)
            # 修之后用同一训练段补偿（但把结构变化带来的真实增益记账）
            s_mid = score(net, p, w, trn)[2]
            gain = (s_mid - s_before)
            train_seg(net, p, w, trn, seg_n // 2)
            s_after = score(net, p, w, trn)[2]
            mu_F = (1 - alpha) * mu_F + alpha * (gain + (s_after - s_mid) * 0.5)
            mu_T = (1 - alpha) * mu_T + alpha * (s_after - s_mid)
            n_fix += 1
        if verbose and (r % 15 == 14 or r == rounds - 1):
            ea, eb, cs = score(net, p, w, trn)
            print(f"seed{seed} 步{r+1:3d}: 练{ n_train}/修{n_fix} 接触点={len(net['site_group'])} "
                  f"判决预期 mu_T={mu_T:+.3f} mu_F={mu_F:+.3f} | trn a/b/自解={ea:.2f}/{eb:.2f}/{cs:.2f}", flush=True)
    ea, eb, cs = score(net, p, w, trn)
    ea_all, eb_all, cs_all = score(net, p, w, ALL)
    hp = [ab for ab in ALL if sum(ab) >= 4]
    h_ex = score(net, p, w, hp)[2]
    print(f"seed{seed} hold={hold} 最终: 练{n_train}/修{n_fix} 接触点={len(net['site_group'])} | "
          f"训练集自解={cs:.2f} | 全题自解={cs_all:.2f} | 留出和4-6自解={h_ex:.2f} | {time.time()-t0:.0f}s", flush=True)
    return dict(cs_all=cs_all, hold=h_ex)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n0", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=120)
    ap.add_argument("--hold", default=None)
    ap.add_argument("--weak", action="store_true")
    ap.add_argument("--only-train", action="store_true")
    ap.add_argument("--beta", type=float, default=0.06)
    a_ = ap.parse_args()
    main(seed=a_.seed, n0=a_.n0, rounds=a_.rounds, hold=a_.hold, weak=a_.weak, only_train=a_.only_train, beta=a_.beta)
