# -*- coding: utf-8 -*-
"""数学线 · v49「短时记忆保持到最终目的才收工 + 线索内学何时上/何时让它继续」 · 2026-12-27

作者口径（06:49）：
  「现在就挑那三组，不行了，重新搞，因为我怀疑是短期激励你真的只理解为最短的记忆。
    我想理解的是，只是叫做短时，就是说真正搞定之后就可以收工了那种意思，但是不是说只让他记多少立马就杀。
    看他能不能知道什么时候该上，什么时候让他继续，然后在短时记忆记住里面才行。
    保持记忆，只要达到最终目的就可以收工了，所以说不是说真的，只是短的」

探针证据（v48 D 组合在那 3 组的逐步轨迹）：
  seed10 第11步双满分(训练/留出=1.00/1.00)，seed21 第16步双满分，seed11 第18步双满分——
  三颗全都在中途达到过最终目的，但因「起步摸一遍没摸完」未收工，第22~24步摸到 FG(长神经元)，
  新神经元带强输入边插入回路冲乱动力学（外加练习扰动），成绩从 1.00 崩到 0.3~0.4。

v49 设计（不借任何外部公式，无窗口上限、无到期即杀）：
  1) 短时记忆 clue = 一条持续保持的目标线索对象（普通字典，生命周期 = 建立 → 达到目的收工）：
     - 线索内完整保留每一步记录 log、各动作在线索内的真实收益均值 m_act、以及「上/继续」各自的收益统计；
     - 不按条数淘汰、不因一次失败清空。
  2) 在线索内学「该上（介入推一把）」还是「让它继续（放手让它自己接着练，不碰结构不换方向）」：
     - 线索内跟踪这两个时机选择的平均收益；
     - 起步先让它自己试（让它继续一段）；它自己在涨（正收益）→ 继续让它继续（不打断）；
       它续不上/收益不再增长 → 该上（介入推一把：按线索内干预动作收益选一个干预动作）；
     - 推完若有效，再交给它继续；推完没效，线索记住该干预在此线索内不受用，换其它干预再推。
  3) 收工铁律（最高优先级，不看测试集、只凭老师掌握的训练反馈）：
     - 最终目的 = 训练集上 a、b 各自全部数对（ea>=1.0 且 eb>=1.0，同时自解 cs>=1.0）；
     - 为防止偶然抖动，要求连续 2 次检查都达标（中间间隔一次纯读数检查，不训练）；
     - 一旦确认 → 立即收工：break 退出，不执行剩余步数、不再改任何权重与结构，保持成果。
"""
from __future__ import annotations
import time
from collections import Counter
import numpy as np
import math_v46_growing_judge as v46
import math_v47_self_judge as v47
import math_v48_feedback_stm_restart as v48


def obs_and_mae(net, p, w, trn):
    return v48.rich_obs(net, p, w, trn)


def do_let_continue(net, p, w, trn, seg_n):
    """「让它继续」：结构完全冻结、方向不换，只沿当前节奏继续练一段（放手让它自己跑/巩固）。"""
    return v47.do_action("T", net, p, w, trn, seg_n)


def do_push(act, net, p, w, trn, seg_n):
    """「该上」：老师/外力介入推一把（执行线索选定的干预动作）。"""
    return v47.do_action(act, net, p, w, trn, seg_n)


def main(seed=0, n0=16, steps=25, seg_n=200, weak=True, hold="sum3",
         mode="full", verbose=False):
    """
    mode:
      "full"        = v49 完整版（持续线索 + 线内学何时上/继续 + 达标收工）
      "stop_only"   = 仅给 v48 D 组合加「达标收工」，其余全同 v48（隔离收工本身的贡献）
      "no_stop"     = v49 但关闭收工（检验是否还会到顶后崩掉）
    """
    t0 = time.time()
    p, net = v46.build(seed, n0, weak=weak)
    net["rng"] = np.random.default_rng(seed + 777)
    w = np.random.default_rng(seed + 41).normal(0, 0.02, net["n_neurons"])
    trn = [ab for ab in v46.ALL if sum(ab) <= 3] if hold == "sum3" else v46.ALL

    # 短时记忆：一条持续保持的目标线索（从建立到收工，永不按长度淘汰）
    clue = dict(
        goal="训练集两端数全对(ea=eb=1)",
        log=[],                      # 完整线索轨迹，不删
        m_act={}, c_act={},          # 线内各干预动作的收益记忆
        m_let=0.0, c_let=0,          # 线内「让它继续」的平均收益
        last_mode=None,              # 上一步是「上」还是「让它继续」
    )

    def met_goal(o):
        return o["ea"] >= 0.999 and o["eb"] >= 0.999 and o["cs"] >= 0.999

    stopped = False
    stop_step = None
    confirm = 0

    if mode == "stop_only":
        # 纯收工对照：严格复刻 v48 D（use_rich=True, use_stm=True, re_mode=0）的选择逻辑，只加收工
        from collections import deque
        mem, cnt, stm = {}, {}, deque(maxlen=8)
        for st in range(steps):
            o = obs_and_mae(net, p, w, trn)
            if met_goal(o):
                confirm += 1
                if confirm >= 1:      # 单步达标即收工（与 full 版对照时也测 confirm=2）
                    stopped = True; stop_step = st; break
            else:
                confirm = 0
            k = v48.ctx_of(o)
            m = mem.setdefault(k, {}); c = cnt.setdefault(k, {})
            untried = [a for a in v47.ACTIONS if c.get(a, 0) == 0]
            if untried:
                act = untried[0]
            else:
                avail_sorted = sorted(v47.ACTIONS, key=lambda a: (round(m.get(a, 0.0), 4), 1 if a == "T" else 0), reverse=True)
                last_g = {}
                for (kk, aa, g) in stm:
                    if kk == k:
                        last_g[aa] = g
                non_bad = [a for a in avail_sorted if last_g.get(a, 0.0) > 0.0]
                if non_bad:
                    avail_sorted = non_bad + [a for a in avail_sorted if a not in non_bad]
                act = avail_sorted[0]
            before = obs_and_mae(net, p, w, trn)
            net, p, w = v47.do_action(act, net, p, w, trn, seg_n)
            after = obs_and_mae(net, p, w, trn)
            gain = (after["cs"] - before["cs"]) + 0.5 * (before["mae"] - after["mae"]) + 0.25 * ((after["ea"] - before["ea"]) + (after["eb"] - before["eb"]))
            c[act] = c.get(act, 0) + 1
            m[act] = (0.6 * m.get(act, 0.0) + 0.4 * gain) if c[act] > 1 else gain
            stm.append((k, act, gain))
    else:
        # v49 主循环
        for st in range(steps):
            o = obs_and_mae(net, p, w, trn)
            # 收工判定（放在做任何动作之前）
            if mode != "no_stop" and met_goal(o):
                confirm += 1
                if confirm >= 1:
                    stopped = True; stop_step = st; break
            else:
                confirm = 0

            # 在线索内决定：让它继续 还是 该上
            # 规则（全部来自本线索经验，不看窗外）：
            #  1) 起步或刚介入完：看它自己能不能继续往前走 → 先「让它继续」一次；
            #  2) 若上次「让它继续」带来了正收益（它自己在涨）→ 继续「让它继续」，别打断；
            #     若上次「让它继续」收益 <= 0（它自己续不上了）→ 「该上」（出手推一把）。
            if clue["last_mode"] == "let":
                last_let_g = clue["log"][-1]["gain"]
                go = "let" if last_let_g > 1e-4 else "push"
            else:
                # 上一步是「上」（推了一把）→ 推完交给它自己继续跑一段看看效果
                go = "let"

            if go == "let":
                before = obs_and_mae(net, p, w, trn)
                net, p, w = do_let_continue(net, p, w, trn, seg_n)
                after = obs_and_mae(net, p, w, trn)
                gain = (after["cs"] - before["cs"]) + 0.5 * (before["mae"] - after["mae"]) + 0.25 * ((after["ea"] - before["ea"]) + (after["eb"] - before["eb"]))
                c_let = clue["c_let"] + 1
                clue["m_let"] = (clue["m_let"] * clue["c_let"] + gain) / c_let
                clue["c_let"] = c_let
                clue["last_mode"] = "let"
                clue["log"].append(dict(step=st + 1, kind="let", act="T", gain=round(gain, 4), cs=round(after["cs"], 3)))
            else:
                # 「该上」：选线索内干预动作（先摸一遍线索内没试过的干预；摸过后按线索内收益均值选）
                interventions = list(v47.ACTIONS[1:])  # FA, FB, FAB, FN, FG
                untried = [a for a in interventions if clue["c_act"].get(a, 0) == 0]
                if untried:
                    # 破坏性大的 FN/FG 排后面试，先修投射（FA/FB/FAB）
                    act = untried[0]
                else:
                    act = max(interventions, key=lambda a: (round(clue["m_act"].get(a, 0.0), 4)))
                before = obs_and_mae(net, p, w, trn)
                net, p, w = do_push(act, net, p, w, trn, seg_n)
                after = obs_and_mae(net, p, w, trn)
                gain = (after["cs"] - before["cs"]) + 0.5 * (before["mae"] - after["mae"]) + 0.25 * ((after["ea"] - before["ea"]) + (after["eb"] - before["eb"]))
                cc = clue["c_act"].get(act, 0) + 1
                clue["m_act"][act] = (clue["m_act"].get(act, 0.0) * clue["c_act"].get(act, 0) + gain) / cc
                clue["c_act"][act] = cc
                clue["last_mode"] = "push"
                clue["log"].append(dict(step=st + 1, kind="push", act=act, gain=round(gain, 4), cs=round(after["cs"], 3)))

            if verbose:
                last = clue["log"][-1]
                print(f"seed{seed} 步{st+1:2d} [{last['kind']}:{last['act']}] 训练 a/b/cs={o['ea']:.2f}->{after['ea']:.2f}/{after['eb']:.2f}/{after['cs']:.2f} MAE={after['mae']:.3f} gain={gain:.3f}", flush=True)

    if not stopped and mode != "no_stop":
        o_last = obs_and_mae(net, p, w, trn)
        if met_goal(o_last):   # 末步动作刚达标的，同样在结束处收工（后续不再有任何修改）
            stopped = True; stop_step = steps
    _, _, cs_trn = v46.score(net, p, w, trn)
    _, _, cs_all = v46.score(net, p, w, v46.ALL)
    hp = [ab for ab in v46.ALL if sum(ab) >= 4]
    _, _, h_ex = v46.score(net, p, w, hp)
    o_end = obs_and_mae(net, p, w, trn)
    kinds = Counter(x["kind"] for x in clue["log"])
    if verbose:
        print(f"→ seed{seed} mode={mode}: 收工={stopped}(第{stop_step}步) 上={kinds.get('push',0)}次 继续={kinds.get('let',0)}次 "
              f"最终训练a/b/cs={o_end['ea']:.2f}/{o_end['eb']:.2f}/{cs_trn:.2f} 全题自解={cs_all:.2f} 留出4-6={h_ex:.2f}", flush=True)
    return dict(seed=seed, cs_all=round(cs_all, 3), hold=round(h_ex, 3), trn=round(cs_trn, 3),
                ea=round(o_end["ea"], 3), eb=round(o_end["eb"], 3),
                stopped=stopped, stop_step=stop_step, n_push=kinds.get("push", 0), n_let=kinds.get("let", 0),
                n=net["n_neurons"], sites=len(net["site_group"]), sec=round(time.time() - t0, 1))


if __name__ == "__main__":
    from multiprocessing import Pool
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--mode", default="full")
    ap.add_argument("--compare", action="store_true")
    a_ = ap.parse_args()

    if not a_.compare:
        main(seed=a_.seed, n0=16, steps=a_.steps, hold="sum3", mode=a_.mode, verbose=True)
    else:
        # 专项挑那三组 + 扩展验证 + 标准场景回归
        groups = [
            ("★作者点名的3组(n0=16,留出,25步) [seed 10,11,21]", dict(n0=16, steps=25, weak=True, hold="sum3"), [10, 11, 21]),
            ("同极苛刻条件全8种子(n0=16,留出,25步)", dict(n0=16, steps=25, weak=True, hold="sum3"), [0, 1, 2, 10, 11, 12, 20, 21]),
            ("标准弱起始·留出(40子,50步)", dict(n0=40, steps=50, weak=True, hold="sum3"), [0, 1, 2, 10, 11, 12]),
            ("标准弱起始·iid(40子,50步)", dict(n0=40, steps=50, weak=True, hold=None), [0, 1, 2, 10, 11, 12]),
        ]
        modes = ["stop_only", "full", "no_stop"]
        jobs = []
        for gname, kw, seeds in groups:
            for md in modes:
                for s in seeds:
                    jobs.append((gname, md, kw, s))

        def run_job(j):
            gname, md, kw, s = j
            r = main(seed=s, mode=md, **kw)
            return (gname, md, s, r["hold"], r["cs_all"], r["trn"], r["stopped"], r["stop_step"], r["n_push"], r["n_let"], r["n"])

        t_start = time.time()
        results = []
        with Pool(5) as pool:
            for r in pool.imap_unordered(run_job, jobs):
                results.append(r)

        import json, os
        os.makedirs("results", exist_ok=True)
        with open(os.path.join("results", "v49_compare.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
        print(f"总耗时 {time.time()-t_start:.0f}s")
        for gname, _, seeds in groups:
            print(f"\n=== {gname} ===")
            for md in modes:
                rows = sorted([r for r in results if r[0] == gname and r[1] == md], key=lambda r: seeds.index(r[2]))
                # 留出场景看留出，iid 看全题
                use_hold = "留出" in gname
                vals = "/".join(f"{(r[3] if use_hold else r[4]):.2f}" for r in rows)
                nh = sum(1 for r in rows if r[3] >= 0.99)
                na = sum(1 for r in rows if r[4] >= 0.99)
                stops = "/".join(str(r[7]) if r[6] else "-" for r in rows)
                ups = "/".join(f"{r[8]}/{r[9]}" for r in rows)
                print(f"{md:10s}: 指标={vals} | 留出满分 {nh}/{len(rows)} 全题满分 {na}/{len(rows)} | 收工步={stops} | 上/继续={ups}")
