# -*- coding: utf-8 -*-
"""数学线 · v48「多收集反馈 + 起步短记忆 + 不行就下次重新发育」判决器 · 2026-12-27

作者口径（06:37）：
  「判决器也要给他另外加收集多一点反馈。就是说他能多知道一点这些起步的消息之类的……
    给他起步时候加一个短一点记忆，就说让他能知道上一次这条路不太行，
    因为我们打算是他发现这条不太行，下次发育就重新来。还是说你现在这样子已经行了」

在 v47（不借公式三规则）基础上，只加作者点名的三样东西，不引外部公式/beta：
  1) 多收集反馈：收益不再只看离散 exact 变化（接近满分时常为 0，把「快好了」误判成「没用」），
     还看连续读数误差 MAE 的改善、两端各自错误、规模/接触点状态——起步消息更足。
  2) 起步短记忆 stm（ deque，窗口 W 段）：记住「上一次/最近这条路不太行」——
     某动作最近一次在相似情境结果差且刚发生不久 → 近期主动避开（不是写死冷却 3 段）。
  3) 新动作 RE「下次发育重新来」：结构退回新随机起点的初始发育（换发育随机种子重长，不走同一条老路），
     读数重新练一段；判决器长时经验保留、短记忆带着上次教训进入新一轮。
     触发也靠它自己的规则：短记忆显示「当前情境下几条路最近都没走通」→ 优先试 RE。

正交消融结论（228 组实验，详见 数学v48_反馈短记忆与重开对照_2026-12-27.md）：
  - 多反馈 与 短记忆 单独加都不稳（各 31/38），合起来（默认 D 组合）最好（35/38，把苛刻留出 4/6 拉到 6/6）：
    多反馈区分「误差在缩小只是没立刻涨分」与「真没进展」，短记忆才不会误杀好路。
  - 谨慎重开（re_mode=2）在 228 组中触发 0 次（多余）；急触发重开则有害（反复推倒未练成的结构）。
    故默认 re_mode=0（保留开关供后续跨大任务场景研究）。

用法：
  python3 math_v48_feedback_stm_restart.py --seed 0 --weak
  或直接跑对照：python3 math_v48_feedback_stm_restart.py --compare
"""
from __future__ import annotations
import time
from collections import deque, Counter
from dataclasses import replace
import numpy as np
import math_v46_growing_judge as v46
import math_v47_self_judge as v47

ACTIONS7 = ("T", "FA", "FB", "FAB", "FN", "FG", "RE")


def rich_obs(net, p, w, pairs):
    """多收集的反馈：两端离散正确率、连续 MAE（更细的消息）、自解率、规模与接触点。"""
    ea = eb = cs = 0
    ma = mb = 0.0
    for a, b in pairs:
        h4, h8 = v46.sim(net, a, b, p)
        ra = float(np.clip(np.dot(w, h4), 0, 3)); rb = float(np.clip(np.dot(w, h8), 0, 3))
        ah, bh = int(round(ra)), int(round(rb))
        ea += int(ah == a); eb += int(bh == b); cs += int(ah + bh == a + b)
        ma += abs(ra - a); mb += abs(rb - b)
    n = max(1, len(pairs))
    nA = int((net["site_group"] == 0).sum()); nB = int((net["site_group"] == 1).sum())
    return dict(ea=ea / n, eb=eb / n, cs=cs / n, mae=(ma + mb) / (2 * n),
                nA=nA, nB=nB, n=net["n_neurons"], nst=len(net["site_group"]))


def do_re(net, p, w, trn, seg_n, base_seed, weak, n0, re_count):
    """重新发育：换一个新的发育随机起点重长结构（不重复同一条老路），读数重新练一段。"""
    new_seed = base_seed + 1000 * re_count
    p2, net2 = v46.build(new_seed, n0, weak=weak)
    w2 = np.random.default_rng(new_seed + 41).normal(0, 0.02, net2["n_neurons"])
    net2["rng"] = np.random.default_rng(new_seed + 777)
    net2["_seg_counter"] = net.get("_seg_counter", 0) + 1
    net2, p2, w2 = v47.do_action("T", net2, p2, w2, trn, seg_n)  # 重新练满一段（与其它动作同量级成本）
    return net2, p2, w2


def ctx_of(o):
    """情境 = 两端哪端错 + 连续误差粗档（起步反馈更细，但仍保持少量类别能摸得完）。"""
    ka = 0 if o["ea"] >= 1.0 else (1 if o["ea"] >= 0.75 else 2)
    kb = 0 if o["eb"] >= 1.0 else (1 if o["eb"] >= 0.75 else 2)
    m = o["mae"]
    km = 0 if m < 0.15 else (1 if m < 0.5 else 2)
    return (ka, kb, km)


def main(seed=0, n0=40, steps=50, seg_n=200, weak=True, hold=None,
         use_rich=True, use_stm=True, re_mode=0, stm_w=8, min_re_gap=12, verbose=False):  # 默认D组合（正交消融冠军）
    """正交开关：
      use_rich: 多收集反馈（连续 MAE + 两端正确率进收益；False 则同 v47 只看离散 cs 差）
      use_stm:  起步短记忆（「上一次这条路不太行 → 下一步先换别的路」，不再只是固定冷却）
      re_mode:  0=无重来；2=谨慎重来（充分练过、长短期都没正收益的长期僵局才允许，且两次重来至少隔 min_re_gap 段）
    """
    t0 = time.time()
    base_seed = seed
    p, net = v46.build(seed, n0, weak=weak)
    net["rng"] = np.random.default_rng(seed + 777)
    w = np.random.default_rng(seed + 41).normal(0, 0.02, net["n_neurons"])
    trn = [ab for ab in v46.ALL if sum(ab) <= 3] if hold == "sum3" else v46.ALL
    acts = tuple(list(v47.ACTIONS) + (["RE"] if re_mode > 0 else []))

    mem, cnt = {}, {}
    stm = deque(maxlen=stm_w)
    hist_act = []
    re_count = 0
    last_re_step = -999

    def observe():
        if use_rich:
            return rich_obs(net, p, w, trn)
        ea, eb, cs = v46.score(net, p, w, trn)
        return dict(ea=ea, eb=eb, cs=cs, mae=1.0 - cs, nA=0, nB=0, n=net["n_neurons"], nst=len(net["site_group"]))

    for st in range(steps):
        o_now = observe()
        k = ctx_of(o_now) if use_rich else (1 if o_now["ea"] < 1 else 0, 1 if o_now["eb"] < 1 else 0)
        m = mem.setdefault(k, {}); c = cnt.setdefault(k, {})

        # 起步摸一遍（不含 RE；RE 不靠硬摸，只在僵局规则出现时才试）
        untried = [a for a in v47.ACTIONS if c.get(a, 0) == 0]
        act = None
        if untried:
            act = untried[0]
        else:
            avail = [a for a in v47.ACTIONS]
            # 规则：长时收益均值优先
            avail_sorted = sorted(avail, key=lambda a: (round(m.get(a, 0.0), 4), 1 if a == "T" else 0), reverse=True)
            if use_stm:
                # 短记忆：「上一次这条路不太行」→ 最近一次做 a 且 gain<=0 的，往后排（除非全都是 recent_bad）
                stm_ctx = [(aa, g) for (kk, aa, g) in stm if kk == k]
                last_g = {}
                for aa, g in stm_ctx:
                    last_g[aa] = g
                non_bad = [a for a in avail_sorted if last_g.get(a, 0.0) > 0.0]
                if non_bad:
                    avail_sorted = non_bad + [a for a in avail_sorted if a not in non_bad]
            act = avail_sorted[0]

            # 谨慎版重来规则：不是「刚试几次没成就重来」，而是「本情境所有非RE动作都已有足够经验、
            # 且历史平均收益全 <=0（长期僵局）+ 短记忆窗口内总收益也 <=0 + 距上次重来已隔足够练的时间」
            if re_mode == 2:
                mature = all(c.get(a, 0) >= 2 for a in v47.ACTIONS)
                all_m_nonpos = all(m.get(a, 0.0) <= 0.0 for a in v47.ACTIONS)
                stm_g_sum = sum(g for (_, _, g) in stm)
                cooled = (st - last_re_step) >= min_re_gap
                re_also_stale = (c.get("RE", 0) >= 2 and m.get("RE", 0.0) <= 0.0)
                if mature and all_m_nonpos and stm_g_sum <= 0.0 and cooled and not re_also_stale:
                    act = "RE"

        before = observe()
        if act == "RE":
            re_count += 1
            last_re_step = st
            net, p, w = do_re(net, p, w, trn, seg_n, base_seed, weak, n0, re_count)
        else:
            net, p, w = v47.do_action(act, net, p, w, trn, seg_n)
        after = observe()
        if use_rich:
            gain = (after["cs"] - before["cs"]) + 0.5 * (before["mae"] - after["mae"]) \
                   + 0.25 * ((after["ea"] - before["ea"]) + (after["eb"] - before["eb"]))
        else:
            gain = after["cs"] - before["cs"]

        c[act] = c.get(act, 0) + 1
        prev = m.get(act, 0.0)
        m[act] = 0.6 * prev + 0.4 * gain if c[act] > 1 else gain
        stm.append((k, act, gain))
        hist_act.append(act)

    _, _, cs_all = v46.score(net, p, w, v46.ALL)
    hp = [ab for ab in v46.ALL if sum(ab) >= 4]
    _, _, h_ex = v46.score(net, p, w, hp)
    if verbose:
        print(f"seed{seed}: 动作分布={dict(Counter(hist_act))} RE={re_count} 全题={cs_all:.2f} 留出={h_ex:.2f} ({time.time()-t0:.0f}s)", flush=True)
    return dict(cs_all=round(cs_all, 3), hold=round(h_ex, 3), re=re_count, sites=len(net["site_group"]))


if __name__ == "__main__":
    from multiprocessing import Pool
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strong", action="store_true")
    ap.add_argument("--n0", type=int, default=40)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--hold", default=None)
    ap.add_argument("--no-stm", action="store_true")
    ap.add_argument("--no-rich", action="store_true")
    ap.add_argument("--re-mode", type=int, default=0, help="0=不重开(推荐)；2=谨慎重来")
    ap.add_argument("--compare", action="store_true")
    a_ = ap.parse_args()

    if not a_.compare:
        main(seed=a_.seed, n0=a_.n0, steps=a_.steps, weak=not a_.strong, hold=a_.hold,
             use_rich=not a_.no_rich, use_stm=not a_.no_stm, re_mode=a_.re_mode, verbose=True)
    else:
        scenarios = [
            ("弱起始·iid", dict(weak=True, hold=None, n0=40, steps=50), [0, 1, 2, 10, 11, 12]),
            ("弱起始·留出", dict(weak=True, hold="sum3", n0=40, steps=50), [0, 1, 2, 10, 11, 12]),
            ("强起始·iid", dict(weak=False, hold=None, n0=40, steps=50), [0, 1, 2, 10, 11, 12]),
            ("苛刻·n0=16·iid", dict(weak=True, hold=None, n0=16, steps=30), [0, 1, 2, 10, 11, 12]),
            ("苛刻·n0=16·留出", dict(weak=True, hold="sum3", n0=16, steps=30), [0, 1, 2, 10, 11, 12]),
            ("苛刻·n0=16·留出·更紧预算25步", dict(weak=True, hold="sum3", n0=16, steps=25), [0, 1, 2, 10, 11, 12, 20, 21]),
        ]
        variants = [
            ("A_v47原版(都不加)", dict(use_rich=False, use_stm=False, re_mode=0)),
            ("B_只加多反馈", dict(use_rich=True, use_stm=False, re_mode=0)),
            ("C_只加短记忆", dict(use_rich=False, use_stm=True, re_mode=0)),
            ("D_多反馈+短记忆", dict(use_rich=True, use_stm=True, re_mode=0)),
            ("E_D加谨慎重来", dict(use_rich=True, use_stm=True, re_mode=2)),
            ("F_多反馈+谨慎重来(无短记忆)", dict(use_rich=True, use_stm=False, re_mode=2)),
        ]
        jobs = []
        for sname, kw, seeds in scenarios:
            for vname, vk in variants:
                for s in seeds:
                    jobs.append((sname, vname, kw, s, vk))

        def run_job(j):
            sname, vname, kw, s, vk = j
            r = main(seed=s, n0=kw["n0"], steps=kw["steps"], weak=kw["weak"], hold=kw["hold"], **vk)
            return (sname, vname, s, r["cs_all"], r["hold"], r["re"])

        t_start = time.time()
        results = []
        with Pool(5) as pool:
            for i, r in enumerate(pool.imap_unordered(run_job, jobs)):
                results.append(r)
                if (i + 1) % 30 == 0:
                    print(f"进度 {i+1}/{len(jobs)} ({time.time()-t_start:.0f}s)", flush=True)

        import json, os
        os.makedirs("results", exist_ok=True)
        with open(os.path.join("results", "v48_ablation.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
        tot_pass = {vname: [0, 0] for vname, _ in variants}
        for sname, _, seeds in scenarios:
            print(f"\n=== {sname} ===")
            metric = 4 if "留出" in sname else 3
            for vname, _ in variants:
                rows = sorted([r for r in results if r[0] == sname and r[1] == vname], key=lambda r: r[2])
                vals = "/".join(f"{r[metric]:.2f}" for r in rows)
                mv = sum(r[metric] for r in rows) / len(rows)
                npass = sum(1 for r in rows if r[metric] >= 0.99)
                tot_pass[vname][0] += npass; tot_pass[vname][1] += len(rows)
                res_s = "/".join(f"{r[5]}" for r in rows)
                print(f"{vname:24s}: {vals} (均{mv:.3f}) | 满分 {npass}/{len(rows)} | RE次数={res_s}")
        print("\n=== 全部场景总满分率汇总 ===")
        for vname, (p_, n_) in tot_pass.items():
            print(f"{vname:24s}: {p_}/{n_} = {p_/n_:.3f}")
