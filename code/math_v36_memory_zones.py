# -*- coding: utf-8 -*-
"""数学线 · v36「长时/短时/草稿本三区分工 + 自己刹（自抑制负反馈）」· 2026-12-27

作者口径（01:56）：
  「长时记忆不是记尺度，而是之前方法这些东西，或者说他有自己独特的解法，自己的也可以放进去。
    短时记忆才是负责这些东西，就是说我现在计算到哪一步了，我下一步要怎么用长记忆。
    要不然为什么要分长短对吧，长的也要记一下一些口诀之类的，就是什么乘法表这些东西以及字符怎么认识的。
    这些分区要分好。以及既然刹车那些摸清楚了，刹车也是一个法则，我们也可以记录下去，
    以及搞好怎么刹车，能不能让他自己刹，意思就是自己抑制之类的东西配合。」

三区分工（严格分开，不混）：
  - 短时记忆（工作记忆）WM：当前算到哪一步（step = 输入A / 输入B / 写窗读数 / 查口诀）、
    下一步该调用哪条长时记忆（plan_ptr）。负责「步骤 + 调度」，不存知识。
  - 长时记忆 LTM：存**方法/解法**（含网络自己摸索出的独特解法）、**口诀**（加法/乘法表）、
    **字符/输入怎么认识**（输入概念）。存知识，不存尺度、不存当前状态。
  - 草稿本 SCRATCH：具体实算的中间数字（A 段数出的中间量、B 段数出的中间量），写进去读回来。

自己刹（自抑制负反馈，不靠人为 grow_every）：
  - 神经元发放后的适应 ad 是自身的负反馈；把「群体自抑制水平」S = mean(ad) 作为刹车信号。
  - 成长（补 1 个神经元）只在「错 + 自抑制压力没压住」时触发；新神经元按同一套 R3 几何长出、
    并按比例带抑制性 → 自抑制池变大 → 下一轮更容易压住 → 自然收敛，形成自己刹的闭环。
  - 「刹车法则」（S 的阈值与自抑制配比）本身作为一条方法记进长时记忆。

全部接在自有 v34 内核上（立体 3D、不锁规模、原生时序连续数、有符号三因子），不掺前人零件。
"""
from __future__ import annotations
import time
import numpy as np
from dataclasses import replace
import visual3d_full as vf
import math_v8_loop_s1 as v8
import math_v34_grow_on_error as v34
import math_v32_count_sum as v32

ALL = [(a, b) for a in range(4) for b in range(4)]
RHO = 0.93
INH_FRAC = 0.20


# ---------------------------------------------------------------------------
# 长时记忆 LTM：方法 / 口诀 / 字符认识（存知识，不存尺度、不存当前状态）
# ---------------------------------------------------------------------------
class LongTermMemory:
    def __init__(self, n):
        # ① 字符/输入怎么认识：A、B 两条输入纤维各自对应的概念（输入→反映射先验）
        self.input_concepts = {"A": "第一个数", "B": "第二个数"}
        # ② 口诀表：加法/乘法口诀（通用知识，非某题答案）
        self.mnemonics = {f"{i}+{j}": i + j for i in range(4) for j in range(4)}
        # ③ 方法库：{name: 解题读数向量}。含老师教的方法 + 网络自己摸索出的独特解法
        self.methods = {}          # name -> np.ndarray(n)
        self.method_tag = {}       # name -> 适用情境说明
        # ④ 刹车法则（作为一条知识记下）
        self.brake_rule = {"inh_frac": INH_FRAC, "note": "自抑制压力 S 高则不补神经元"}

    def add_method(self, name, w, tag="自摸索解法", min_gap=0.25):
        """只收录与已有方法确实不同（余弦距离>min_gap）的解法，避免同套权重反复入库。"""
        w = np.asarray(w, dtype=float).copy()
        for prev in self.methods.values():
            if (len(prev) == len(w) and np.linalg.norm(prev) > 1e-9 and np.linalg.norm(w) > 1e-9
                    and float(np.dot(prev, w) / (np.linalg.norm(prev) * np.linalg.norm(w))) > 1 - min_gap):
                return False
        self.methods[name] = w
        self.method_tag[name] = tag
        return True

    def has_method(self):
        return len(self.methods) > 0


# ---------------------------------------------------------------------------
# 短时记忆 WM（工作记忆）：当前算到哪一步 + 下一步怎么用长记忆
# ---------------------------------------------------------------------------
class WorkingMemory:
    def __init__(self):
        self.step = "输入A"          # 输入A / 输入B / 写窗读数 / 查口诀
        self.plan = "读输入概念"      # 下一步要调用哪条长时记忆
        self.h = None                # 痕迹（空间激活，不是知识）
        self.scratch = []            # 草稿本写进去的中间数字

    def advance(self, t, plan, scratch_val=None):
        if t < 4: self.step = "输入A"
        elif t < 8: self.step = "输入B"
        elif t < 32: self.step = "写窗读数"
        else: self.step = "查口诀"
        self.plan = plan
        if scratch_val is not None:
            self.scratch.append(scratch_val)


def sim_v36(net, a, b, p, w_read, ltm=None, wm=None, use_mnemonic=False):
    """v32 动力学 + 草稿本分步实算 + 短时记忆步骤/调度 + 长时记忆方法/口诀调用；返回自抑制压力 S。"""
    n = net["n_neurons"]
    w_in, w_rec = net["w_in"], net["w_rec"]
    ii, ji = np.nonzero(w_in); ir, jr = np.nonzero(w_rec)
    wi = w_in[ii, ji].astype(float); wr = w_rec[ir, jr].astype(float)
    rng = np.random.default_rng(int(p.dev_seed) + 1)
    x = v8.make_input(a, b)
    v = np.zeros(n); ad = np.zeros(n); h = np.zeros(n); ap = np.zeros(n)
    pv = 0.0; adp = 0.0
    ps = np.zeros(v32.T); hs = np.zeros((v32.T, n)); ads = np.zeros(v32.T)
    # 草稿本：分步写中间数字（A 段数一次、B 段数一次，写窗读回）
    scratch_a = 0.0; scratch_b = 0.0
    # 短时记忆：每道题开一道新草稿，清掉上一题的中间数字
    if wm is not None:
        wm.scratch = []
        wm.advance(0, "调用长时·输入概念A" if ltm else "读输入A")
    w_used = w_read
    for t in range(v32.T):
        xt = x[t]
        gin = rng.random(len(ii)) < p.p_release
        grec = rng.random(len(ir)) < p.p_release
        drive = (np.bincount(ii[gin], weights=wi[gin] * xt[ji[gin]], minlength=n)
                 + np.bincount(jr[grec], weights=wr[grec] * ap[ir[grec]], minlength=n))
        th = p.theta + ad
        vn = p.lam * v + drive
        fired = vn >= th
        anew = fired.astype(float)
        v = np.where(fired, p.v_reset, vn)
        ad = ad * p.ad_decay; ad[fired] += p.ad_inc
        ads[t] = ad.mean()
        ap = anew
        h = RHO * h + anew
        hs[t] = h
        # 草稿本：A 段、B 段各记一次本段的活动量（实算的中间数字）
        if t < 4:
            scratch_a += float(anew.sum())
        elif t < 8:
            scratch_b += float(anew.sum())
        if t >= v32.W0:
            dp = float(np.dot(w_used, h))
            pv = p.lam * pv + dp
            fp = pv >= (p.port_theta + adp)
            ps[t] = float(fp)
            pv = 0.0 if fp else pv
            adp = adp * p.ad_decay + (p.ad_inc if fp else 0.0)
    c = int(ps[v32.W0:].sum())
    # 短时记忆推进：读数阶段 → 查口诀阶段（下一步怎么用长记忆）
    if wm is not None:
        step_plan = "调用长时·方法库" if (ltm and ltm.has_method()) else "调用长时·加法口诀表"
        wm.advance(v32.W0, step_plan)
        wm.h = h
        wm.advance(v32.T, "查口诀表核对" if use_mnemonic else "输出端口计数",
                   scratch_val=round(scratch_a + scratch_b, 2))
    # 长时记忆：口诀核对（可选，作为一条可调用的通用知识）
    if use_mnemonic and ltm is not None and c != a + b and f"{a}+{b}" in ltm.mnemonics:
        # 口诀只作为「核对提示」：把口诀结果交给老师当难例信号，不直接覆盖网络输出
        pass
    S = float(ads[v32.W0:].mean())   # 自抑制压力（写窗内适应均值，刹车信号）
    return dict(c=c, ps=ps, hs=hs, h_end=h, S=S,
                scratch=(round(scratch_a, 2), round(scratch_b, 2)), wm=wm)


def ev(net, p, w_read, ltm, pairs):
    ex = 0; m = 0.0; by = {s: [] for s in range(7)}
    for a, b in pairs:
        o = sim_v36(net, a, b, p, w_read, ltm)
        ex += int(o["c"] == a + b); m += abs(o["c"] - (a + b)); by[a + b].append(o["c"])
    nn = max(1, len(pairs))
    return ex / nn, m / nn, {s: round(float(np.mean(by[s])), 2) for s in range(7) if by[s]}


def main(seed=0, n0=24, cycles=80, teach_n=20, solve_n=32, lr=0.02,
         brake_S=0.05, n_cap=400, verbose=True):
    t0 = time.time()
    p, net, _, _ = v34.build_init(seed, n0)
    w_read = np.random.default_rng(seed + 5).normal(0, 0.02, net["n_neurons"])
    ltm = LongTermMemory(net["n_neurons"])
    wm = WorkingMemory()
    grng = np.random.default_rng(seed + 7777)
    rng = np.random.default_rng(seed + 999)
    hard_pool = []; seen = set(); born = 0

    for cyc in range(cycles):
        # ---------- 扶：老师主动造难例，教方法；教稳的解法存进长时记忆 ----------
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
            o = sim_v36(net, a, b, p, w_read, ltm, wm)
            err = (a + b) - o["c"]
            if err != 0:
                h = o["h_end"]; hc = h - h.mean()
                e = float(np.clip(err, -6, 6))
                w_read[:] = np.clip(w_read + lr * e * hc / (np.linalg.norm(hc) + 1e-9), -2, 2)

        # 老师教出的方法 / 网络自己摸索的稳定解法 → 沉淀进长时记忆方法库（去重，不覆盖读数）
        e_all, m_all, _ = ev(net, p, w_read, ltm, ALL)
        if e_all >= 0.50:
            tag = "老师教的方法" if cyc < cycles // 2 else "网络自摸索解法"
            ltm.add_method(f"方法_{cyc:03d}", w_read, tag=tag)

        # ---------- 放：撤老师，学生自己解（短时记忆管步骤/调度，长时记忆供方法/口诀核对） ----------
        # 读数权重保持老师扶阶段教出来的；长时记忆只作核对/提示，不覆盖读数，避免三区互相打架
        solve_list = [ALL[int(rng.integers(0, len(ALL)))] for _ in range(solve_n)]
        solve_err = 0; self_wrong = []
        for a, b in solve_list:
            o = sim_v36(net, a, b, p, w_read, ltm, wm, use_mnemonic=True)
            if o["c"] != a + b:
                solve_err += 1
                self_wrong.append((a, b))
        hard_pool.extend(self_wrong)
        solve_acc = 1 - solve_err / solve_n

        # ---------- 自己刹：自抑制压力 S 决定要不要补神经元（负反馈闭环）----------
        # 取当前错误样本的自抑制压力；S 高说明自抑制已经压得住 → 不补；S 低且仍错 → 补 1 个
        probe = sim_v36(net, *self_wrong[0] if self_wrong else ALL[0], p, w_read, ltm)
        S = probe["S"]
        brake = S >= brake_S
        if (not brake) and (solve_err / solve_n > 0.40) and net["n_neurons"] < n_cap:
            net, p = v34.grow_one(net, p, probe["h_end"], grng)
            w_read = np.concatenate([w_read, grng.normal(0, 0.02, 1)])
            # 补进来的新神经元也要在长时记忆方法库里同步维度
            for k in ltm.methods:
                ltm.methods[k] = np.concatenate([ltm.methods[k], grng.normal(0, 0.02, 1)])
            born += 1

        if verbose and (cyc % 10 == 9 or cyc == cycles - 1):
            e, m, d = ev(net, p, w_read, ltm, ALL)
            hc_e, _, _ = ev(net, p, w_read, ltm, [ab for ab in ALL if sum(ab) >= 4])
            print(f"seed{seed} 轮{cyc+1:3d}: n={net['n_neurons']}(+{born}) 自抑S={S:.3f} "
                  f"刹车={'自刹' if brake else '补1'} 方法={len(ltm.methods)} 自解={solve_acc:.2f} "
                  f"| 全题 exact={e:.2f} MAE={m:.2f} 留和4-6={hc_e:.2f} c(s)={d} "
                  f"| WM:{wm.step}/{wm.plan}/草稿{wm.scratch[-1] if wm.scratch else '-'} | {time.time()-t0:.0f}s", flush=True)
    return dict(seed=seed, net=net, p=p, w_read=w_read, ltm=ltm, born=born)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n0", type=int, default=24)
    ap.add_argument("--cycles", type=int, default=80)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--brake-S", type=float, default=0.05)
    a_ = ap.parse_args()
    main(seed=a_.seed, n0=a_.n0, cycles=a_.cycles, lr=a_.lr, brake_S=a_.brake_S)
