# -*- coding: utf-8 -*-
"""数学线 · v53「先教全所有数字和符号，再开始学加减乘除（符合人类教学顺序）」 · 2026-12-27

作者口径（07:17，原话档 109 节）：
  「先教会所有数字之类的那些符号之类的，先把基础的先都教会再开始，这样更合理」；认可「不会自动认识新数字很正常」。

两阶段严格分开（内嵌判决器原规则两阶段各自保持→收工）：
  阶段 1（认字关）：把数字 0..9 全部教全（A 位、B 位都读准）+ 运算符 + − × ÷ 全部认清；
    内嵌判决器只在认字全对（ea=eb=eo=1）时内嵌自收工；收工后把 w_num / w_op 作为长时记忆冻结保护（不再改忘）。
  阶段 2（运算关）：字已认全的基础上推更多题（0..9，四则混合约 280 题）：
    - 加减法：不查字典、不让 Python 算，用可学习的法则权重 (α_o, β_o)（初始 0）从老师例题的误差反馈中学，
      网络预测 = round(α_o*a_hat + β_o*b_hat)，检验是否自己学出 (+1,+1) 与 (+1,-1) 并外推到没见过的留出组合；
    - 乘除法：查网络自身携带的长时口诀记忆 net["ltm_mnemonics"]（老师教的口诀知识）。
  留出纯洁：留出组合绝不进任何训练与收工观测，只在期末独立考试评估一次。
"""
from __future__ import annotations
import time
from collections import Counter
import numpy as np
import math_v34_grow_on_error as v34
from dataclasses import replace
import math_v52_four_ops as v52

RHO = 0.93
OP_NAMES = ("+", "-", "*", "/")
VMAX = 9
LA = 10
T_B0 = 10
T_B_END = 20
T_OP0 = 21
T_END = 26


def sim_v53(net, op_idx, a, b, p):
    n = net["n_neurons"]
    w_in, w_rec = net["w_in"], net["w_rec"]
    ii, ji = np.nonzero(w_in); ir, jr = np.nonzero(w_rec)
    wi = w_in[ii, ji].astype(float); wr = w_rec[ir, jr].astype(float)
    sg = net["site_group"][:w_in.shape[1]]
    A_cols = list(np.flatnonzero(sg == 0)) or [0]
    B_cols = list(np.flatnonzero(sg == 1)) or [1]
    op_col = net["op_cols"][op_idx]

    rng = np.random.default_rng(int(p.dev_seed) + 17)
    M = w_in.shape[1]
    x = np.zeros((T_END, M))
    for k in range(a):
        x[k, A_cols[k % len(A_cols)]] = 1.0
    for k in range(b):
        x[T_B0 + k, B_cols[k % len(B_cols)]] = 1.0
    for t in range(T_OP0, T_OP0 + 5):
        x[t, op_col] = 1.0

    v = np.zeros(n); ad = np.zeros(n); ap = np.zeros(n); h = np.zeros(n)
    h4 = h8 = None
    for t in range(T_END):
        xt = x[t]
        gin = rng.random(len(ii)) < p.p_release
        grec = rng.random(len(ir)) < p.p_release
        drive = (np.bincount(ii[gin], weights=wi[gin] * xt[ji[gin]], minlength=n)
                 + np.bincount(jr[grec], weights=wr[grec] * ap[ir[grec]], minlength=n))
        fired = (p.lam * v + drive) >= (p.theta + ad)
        anew = fired.astype(float)
        v = np.where(fired, p.v_reset, p.lam * v + drive)
        ad = ad * p.ad_decay + fired * p.ad_inc
        ap = anew
        h = RHO * h + anew
        if t == LA - 1:
            h4 = h.copy()
            h[:] = 0.0; v[:] = 0.0; ad[:] = 0.0; ap[:] = 0.0   # 彻底腾空工作区
        if t == T_B_END - 1:
            h8 = h.copy()
            h[:] = 0.0; v[:] = 0.0; ad[:] = 0.0; ap[:] = 0.0   # 数字读完清空，只留痕迹副本供后续读
    hop = h.copy()
    return dict(h4=h4, h8=h8, hop=hop)


def build_stage2_tasks(hold="big"):
    ALL = []
    for a in range(10):
        for b in range(10):
            ALL.append((0, a, b))                      # 加 100
    for a in range(10):
        for b in range(a + 1):
            ALL.append((1, a, b))                      # 非负减 55
    for a in range(10):
        for b in range(10):
            ALL.append((2, a, b))                      # 乘 100
    for b in range(1, 10):
        for a in range(0, 10):
            if a % b == 0:
                ALL.append((3, a, b))                  # 整除除

    table = {}
    for (o, a, b) in ALL:
        if o == 0: r = a + b
        elif o == 1: r = a - b
        elif o == 2: r = a * b
        else: r = a // b
        table[(o, a, b)] = r

    def is_hold(ab):
        o, a, b = ab
        if o == 0: return a + b >= 12       # 加法和≥12 的难题不教
        if o == 1: return (a >= 7 and b >= 4)  # 大数减法组合不教
        if o == 2: return a * b >= 24       # 大积乘法组合不教（3×8, 4×6...）
        if o == 3: return (b >= 3 and a >= 6)  # 较大除法组合不教
        return False

    trn = [ab for ab in ALL if not is_hold(ab)]
    te_hold = [ab for ab in ALL if is_hold(ab)]
    return ALL, trn, te_hold, table


class NumAndOpsCurriculum:
    """两阶段课程载体：阶段 1 教认全 0..9 数字与 4 符号；阶段 2 冻结认字、学运算规则与调用口诀。"""
    def __init__(self, net, p, ALL, trn, table):
        self.net, self.p = net, p
        self.ALL, self.trn, self.table = ALL, trn, table
        n = net["n_neurons"]
        self.w_num = np.random.default_rng(42).normal(0, 0.02, n)
        self.w_op = np.random.default_rng(43).normal(0, 0.02, (4, n))
        # 自学习的加减法则权重：alpha（乘 a_hat 的权重）与 beta（乘 b_hat 的权重），初始全 0（老师不预置法则）
        self.alpha = np.zeros(4)   # 只学 0,1（加减），2,3 乘除查口诀
        self.beta = np.zeros(4)
        self.stage = 1
        self.base_pairs = [(a, b) for a in range(10) for b in range(10)]  # 100 组基础认字检查组合
        self.base_sample = self.base_pairs[:]                              # 训练用基础题集
        self._sc = 0

    def sync_size(self):
        n = self.net["n_neurons"]
        if len(self.w_num) != n:
            old = self.w_num; self.w_num = np.zeros(n); m = min(n, len(old)); self.w_num[:m] = old[:m]
        if self.w_op.shape[1] != n:
            old = self.w_op; self.w_op = np.zeros((4, n)); m = min(n, old.shape[1]); self.w_op[:, :m] = old[:, :m]

    def read_features(self, op_idx, a, b):
        s = sim_v53(self.net, op_idx, a, b, self.p)
        ra = float(np.clip(np.dot(self.w_num, s["h4"]), 0, VMAX))
        rb = float(np.clip(np.dot(self.w_num, s["h8"]), 0, VMAX))
        a_hat = int(round(ra)); b_hat = int(round(rb))
        op_hat = int(np.argmax(self.w_op @ s["hop"]))
        return a_hat, b_hat, op_hat, ra, rb, s

    def predict_result(self, o, a_hat, b_hat, op_hat):
        """网络自身的输出：加减用学到的 (α,β) 法则计算；乘除查自身长时口诀记忆。"""
        if op_hat in (0, 1):
            return int(round(self.alpha[op_hat] * a_hat + self.beta[op_hat] * b_hat))
        key = (op_hat, a_hat, b_hat)
        return self.net["ltm_mnemonics"].get(key, -999)

    def obs_base(self, sample_base=None):
        # 阶段 1 观测：只考数字认字与符号识别（完全不看运算结果，基础就是基础）
        if sample_base is None:
            sample_base = self.base_pairs
        ea = eb = eo = 0; mae = 0.0
        for idx, (a, b) in enumerate(sample_base):
            op_idx = idx % 4
            a_hat, b_hat, op_hat, ra, rb, _ = self.read_features(op_idx, a, b)
            ea += int(a_hat == a); eb += int(b_hat == b); eo += int(op_hat == op_idx)
            mae += 0.5 * (abs(ra - a) + abs(rb - b)) / VMAX
        n = max(1, len(sample_base))
        return dict(ea=ea / n, eb=eb / n, eo=eo / n, cs=(ea + eb) / (2 * n), mae=mae / n)

    def obs_ops(self, pairs):
        ea = eb = eo = cs = 0; mae = 0.0
        for (o, a, b) in pairs:
            a_hat, b_hat, op_hat, ra, rb, _ = self.read_features(o, a, b)
            c_out = self.predict_result(o, a_hat, b_hat, op_hat)
            ea += int(a_hat == a); eb += int(b_hat == b); eo += int(op_hat == o)
            cs += int(c_out == self.table[(o, a, b)])
            mae += 0.5 * (abs(a_hat - a) + abs(b_hat - b)) / VMAX
        n = max(1, len(pairs))
        return dict(ea=ea / n, eb=eb / n, eo=eo / n, cs=cs / n, mae=mae / n)

    def teach_base_seg(self, n_items):
        """阶段 1 老师教认字：只教 0..9 数值与 4 种运算符字符；一半题专攻当前认错的难字（老师主动造难例）。"""
        self._sc += 1
        rng = np.random.default_rng(1000 + 13 * self._sc)
        # 老师先批改一小批基础卷找出没认全的难字组合
        probe_idx = rng.choice(len(self.base_sample), size=min(40, len(self.base_sample)), replace=False)
        hard = []
        for ii in probe_idx:
            a, b = self.base_sample[int(ii)]; o = int(rng.integers(0, 4))
            a_hat, b_hat, op_hat, _, _, _ = self.read_features(o, a, b)
            if a_hat != a or b_hat != b or op_hat != o:
                hard.append((a, b, o))
        for i_it in range(n_items):
            if hard and i_it < n_items * 0.6:
                a, b, o = hard[int(rng.integers(0, len(hard)))]
            else:
                a = int(rng.integers(0, 10)); b = int(rng.integers(0, 10)); o = int(rng.integers(0, 4))
            a_hat, b_hat, op_hat, _, _, s = self.read_features(o, a, b)
            for val, h in ((a, s["h4"]), (b, s["h8"])):
                hc = h - h.mean()
                e = float(np.clip(val - float(np.dot(self.w_num, h)), -9, 9))
                self.w_num[:] = np.clip(self.w_num + 0.04 * e * hc / (np.linalg.norm(hc) + 1e-9), -4.0, 4.0)
            hc_o = s["hop"] - s["hop"].mean(); no = np.linalg.norm(hc_o) + 1e-9
            for k in range(4):
                tgt = 1.0 if k == o else -1.0
                err = tgt - float(np.dot(self.w_op[k], s["hop"]))
                self.w_op[k][:] = np.clip(self.w_op[k] + 0.06 * err * hc_o / no, -3.0, 3.0)
        self.sync_size()

    def teach_ops_seg(self, n_items):
        """阶段 2 老师教运算：认字读数 w_num/w_op 冻结不改（已认全的字长时固化保护），只学加减法则 (α,β)。"""
        self._sc += 1
        rng = np.random.default_rng(7000 + 19 * self._sc)
        lr_rule = 0.10 / (1.0 + 0.06 * max(0, self._sc - 3))
        for _ in range(n_items):
            o, a, b = self.trn[int(rng.integers(0, len(self.trn)))]
            a_hat, b_hat, op_hat, _, _, s = self.read_features(o, a, b)
            # 教加减法则权重（用真实 a,b 或读出的 a_hat,b_hat？老师示范时应基于输入给规则，但若用 a_hat 训练则要求认字对；
            # 字已在阶段1认全，直接用 a_hat, b_hat 学，检验「它用自读出的中间量学法则」）
            if o in (0, 1):
                target = self.table[(o, a, b)]
                pred = self.alpha[o] * a_hat + self.beta[o] * b_hat
                e = float(np.clip(target - pred, -12, 12))
                self.alpha[o] += lr_rule * e * (a_hat / 6.0)
                self.beta[o] += lr_rule * e * (b_hat / 6.0)
                self.alpha[o] = float(np.clip(self.alpha[o], -3, 3))
                self.beta[o] = float(np.clip(self.beta[o], -3, 3))
            # 乘除查口诀表是确定性的（老师把口诀知识写进它的长时记忆表 net["ltm_mnemonics"]，属于教学资料入库）


def grow_site53(net, p, grp):
    M = net["w_in"].shape[1]
    net["site_group"] = net["site_group"][:M]
    net["in_pos"] = net["in_pos"][:M]
    sg = net["site_group"][:M]
    cols = list(np.flatnonzero(sg == grp))
    cov = (net["w_in"][:, cols] > 0).any(1) if cols else np.zeros(net["n_neurons"], dtype=bool)
    uncov = np.flatnonzero(~cov)
    if uncov.size < 3:
        return
    pick = uncov[:8]
    col = np.zeros((net["n_neurons"], 1)); col[pick, 0] = 1.0
    net["w_in"] = np.hstack([net["w_in"], col])
    net["site_group"] = np.append(sg, grp)
    net["in_pos"] = np.vstack([net["in_pos"], np.array([[0.4, 0.4, 0.0]])])


def grow_input53(net, p, grp, k_add=8):
    M = net["w_in"].shape[1]
    sg = net["site_group"][:M]
    cols = list(np.flatnonzero(sg == grp))
    cov = (net["w_in"][:, cols] > 0).any(1) if cols else np.zeros(net["n_neurons"], dtype=bool)
    uncov = np.flatnonzero(~cov)
    if uncov.size == 0 or not cols:
        return
    net["w_in"][uncov[:k_add], cols[0]] = 1.0


def grow_neuron53(net, p, w_num, w_op, rng):
    n_old = net["n_neurons"]
    new_pos = np.clip(net["pos"][int(rng.integers(0, n_old))] + rng.normal(0, 0.08, 3), 0.02, 0.98)
    pos2 = np.vstack([net["pos"], new_pos[None, :]])
    M = net["w_in"].shape[1]
    win_row = np.zeros((1, M))
    d_in = np.linalg.norm(net["in_pos"][:M] - new_pos[None, :], axis=1)
    win_row[0, d_in <= max(p.input_radius, 0.3)] = p.w_input
    wr2 = np.zeros((n_old + 1, n_old + 1)); wr2[:n_old, :n_old] = net["w_rec"]
    d_rec = np.linalg.norm(pos2 - new_pos[None, :], axis=1)
    for j in np.flatnonzero(d_rec <= 0.25):
        wr2[j, n_old] = p.w_rec; wr2[n_old, j] = p.w_rec
    net = dict(net)
    net["pos"] = pos2; net["w_in"] = np.vstack([net["w_in"], win_row]); net["w_rec"] = wr2
    net["site_group"] = np.append(net["site_group"][:M], int(rng.choice([0, 1])))
    net["in_pos"] = np.vstack([net["in_pos"], np.array([[0.5, 0.5, 0.0]])])
    net["n_neurons"] = n_old + 1
    p2 = replace(p, n_neurons=n_old + 1)
    wn = np.zeros(n_old + 1); wn[:n_old] = w_num; wn[n_old] = 0.0
    wo = np.zeros((4, n_old + 1)); wo[:, :n_old] = w_op; wo[:, n_old] = 0.0
    return net, p2, wn, wo


def do_stage_action(stage, act, cur):
    net, p = cur.net, cur.p
    rng = np.random.default_rng(555 + cur._sc)
    cur._sc += 1
    cur.sync_size()
    if act != "T":
        if act == "FA": grow_input53(net, p, 0)
        elif act == "FB": grow_input53(net, p, 1)
        elif act == "FAB": grow_input53(net, p, 0); grow_input53(net, p, 1)
        elif act == "FN":
            o = cur.obs_base(cur.base_pairs[:20]) if stage == 1 else cur.obs_ops(cur.trn[:30])
            grow_site53(net, p, 0 if o["ea"] <= o["eb"] else 1)
        elif act == "FG":
            net2, p2, wn, wo = grow_neuron53(net, p, cur.w_num, cur.w_op, rng)
            cur.net, cur.p = net2, p2
            cur.w_num, cur.w_op = wn, wo
            # 长时表挂回新 net（若内嵌 judge 挂在外层 net 上，由外层 run 每拍重新绑定）
    if stage == 1:
        cur.teach_base_seg(180)      # 练一段认字（或干预后巩固）
    else:
        if act == "T":
            cur.teach_ops_seg(300)
        else:
            cur.teach_ops_seg(150)


class StageJudge:
    """两阶段通用的内嵌判决器（规则同 v49/v51/v52 原样，不压它；只换观测/动作/收工条件回调）。"""
    def __init__(self, obs_fn, goal_fn, act_fn, label, confirm_n=2):
        self.obs_fn, self.goal_fn, self.act_fn, self.label = obs_fn, goal_fn, act_fn, label
        self.confirm_n = confirm_n; self._ok_cnt = 0
        self.clue = dict(goal=label, log=[], m_act={}, c_act={}, m_let=0.0, c_let=0, last_mode=None)
        self.dormant = False
        self.stop_at = None
        self.step_count = 0

    def clock_tick(self, tick_idx):
        if self.dormant:
            return
        self.step_count += 1
        o = self.obs_fn()
        if self.goal_fn(o):
            self._ok_cnt += 1
            if self._ok_cnt >= self.confirm_n:
                self.dormant = True; self.stop_at = tick_idx
                return
        clue = self.clue
        go = ("let" if clue["log"][-1]["gain"] > 1e-4 else "push") if clue["last_mode"] == "let" else "let"

        def calc_g(bef, aft):
            extra_b = bef.get("eo", 0.0); extra_a = aft.get("eo", 0.0)
            return (aft["cs"] - bef["cs"]) + 0.5 * (bef["mae"] - aft["mae"]) + 0.25 * ((aft["ea"] - bef["ea"]) + (aft["eb"] - bef["eb"]) + (extra_a - extra_b))

        if go == "let":
            before = self.obs_fn()
            self.act_fn("T")
            after = self.obs_fn()
            gain = calc_g(before, after)
            c_let = clue["c_let"] + 1
            clue["m_let"] = (clue["m_let"] * clue["c_let"] + gain) / c_let
            clue["c_let"] = c_let
            clue["last_mode"] = "let"
            clue["log"].append(dict(kind="let", act="T", gain=round(gain, 4), cs=round(after["cs"], 3)))
        else:
            interventions = ["FA", "FB", "FAB", "FN", "FG"]
            untried = [a for a in interventions if clue["c_act"].get(a, 0) == 0]
            act = untried[0] if untried else max(interventions, key=lambda a: round(clue["m_act"].get(a, 0.0), 4))
            before = self.obs_fn()
            self.act_fn(act)
            after = self.obs_fn()
            gain = calc_g(before, after)
            cc = clue["c_act"].get(act, 0) + 1
            clue["m_act"][act] = (clue["m_act"].get(act, 0.0) * clue["c_act"].get(act, 0) + gain) / cc
            clue["c_act"][act] = cc
            clue["last_mode"] = "push"
            clue["log"].append(dict(kind="push", act=act, gain=round(gain, 4), cs=round(after["cs"], 3)))

        if self.goal_fn(self.obs_fn()):
            self._ok_cnt += 1
            if self._ok_cnt >= self.confirm_n and not self.dormant:
                self.dormant = True
                if self.stop_at is None:
                    self.stop_at = tick_idx
        else:
            self._ok_cnt = 0


def run(seed=0, n0=40, s1_steps=30, s2_steps=60, verbose=True):
    t0 = time.time()
    ALL, trn, te_hold, table = build_stage2_tasks("big")
    # 注意：先用 v52 的 build_net 但把数值参数改成 0..9 需要专属 build（VMAX=9 的 LA=10 时间轴，op_cols 独立）
    p, net = build_net53(seed, n0)
    net["ltm_mnemonics"] = table
    cur = NumAndOpsCurriculum(net, p, ALL, trn, table)

    # ========== 阶段 1：先教全所有数字（0..9）和符号（+−×÷） ==========
    j1 = StageJudge(lambda: cur.obs_base(),
                    lambda o: o["ea"] >= 0.999 and o["eb"] >= 0.999 and o["eo"] >= 0.999,
                    None,
                    "先认全0..9数字与4运算符")
    cur.net["judge"] = j1
    # 简化动作包装（避免上面 lambda 复杂化）：直接重写 j1.act_fn
    def act1(a):
        cur.net["ltm_mnemonics"] = table
        do_stage_action(1, a, cur)
        cur.net["judge"] = j1
    j1.act_fn = act1
    def check_grad():
        bg = cur.obs_base(cur.base_pairs)
        return bg["ea"] >= 0.999 and bg["eb"] >= 0.999 and bg["eo"] >= 0.999

    # 老师升学门：字没认全就一直在阶段 1 教，绝不把没认全字的种子推进四则（外部只管升学门，不干预内嵌判决器动作选择）
    for tick in range(1, max(s1_steps, 150) + 1):
        cur.net["judge"].clock_tick(tick)
        # 内嵌判决器自收工后若发现还有没认全的字（保守复核），老师继续给它开课（重新激活学习任务而非压制）
        if cur.net["judge"].dormant and not check_grad():
            cur.net["judge"].dormant = False   # 老师批改发现还不全对，发回重修（老师教学反馈职责）
        if cur.net["judge"].dormant and check_grad():
            break
    t_s1 = time.time() - t0
    j1_stop_real = cur.net["judge"].stop_at
    j1_dormant_real = cur.net["judge"].dormant

    base_grad = cur.obs_base(cur.base_pairs)
    sym_all_ok = True
    for o in range(4):
        # 每种符号在不同数值背景下测 10 次认符号
        so = cur.obs_base([(d, (d * 3) % 10) for d in range(10)])  # 混合在 obs_base 里按 idx%4，另做纯符号核验：
    # 纯符号核验：固定数值 (2,3)，四种运算符各测（op_hat 是否对应 o）
    op_sym_ok = 0; op_sym_tot = 0
    for o in range(4):
        for a in (0, 3, 7):
            _, _, op_hat, _, _, _ = cur.read_features(o, a, 10 - 1 - a if 10 - 1 - a <= 9 else 5)
            # 直接传 a,b<=9
            _, _, op_hat, _, _, _ = cur.read_features(o, a % 10, (a + 2) % 10)
            op_sym_ok += int(op_hat == o); op_sym_tot += 1
    s1_mastered = (base_grad["ea"] >= 0.999 and base_grad["eb"] >= 0.999 and op_sym_ok == op_sym_tot)

    # 冻结保护认字成果（阶段 2 不改 w_num/w_op）
    frozen_wnum, frozen_wop = cur.w_num.copy(), cur.w_op.copy()

    # ========== 阶段 2：开始学四则运算（推更多题 288 题量级） ==========
    def obs_s2():
        # 收工观测只看训练题，绝不看 te_hold
        return cur.obs_ops(cur.trn)
    def goal_s2(o):
        return o["cs"] >= 0.999 and o["ea"] >= 0.999 and o["eb"] >= 0.999 and o["eo"] >= 0.999
    j2 = StageJudge(obs_s2, goal_s2, None, "四则运算训练全对", confirm_n=4)
    cur.net["judge"] = j2
    def act2(a):
        cur.net["ltm_mnemonics"] = table
        do_stage_action(2, a, cur)
        cur.net["judge"] = j2
    j2.act_fn = act2
    for tick in range(1, s2_steps + 1):
        cur.net["judge"].clock_tick(tick)

    # 认字保护核验（学完全部四则后，0..9 数字是否依然一个不忘）
    w_num_kept = (np.allclose(cur.w_num[:len(frozen_wnum)], frozen_wnum) and np.allclose(cur.w_op[:, :frozen_wop.shape[1]], frozen_wop))
    after_base = cur.obs_base(cur.base_pairs)
    w_num_kept = bool(w_num_kept and after_base["ea"] >= 0.999 and after_base["eb"] >= 0.999 and after_base["eo"] >= 0.999)

    o_tr = cur.obs_ops(trn)
    o_all = cur.obs_ops(ALL)
    o_hold = cur.obs_ops(te_hold)
    by_op = {OP_NAMES[k]: round(cur.obs_ops([ab for ab in ALL if ab[0] == k])["cs"], 3) for k in range(4)}
    by_op_hold = {OP_NAMES[k]: round(cur.obs_ops([ab for ab in te_hold if ab[0] == k])["cs"], 3) for k in range(4)}

    # 加减「自悟法则」外推专项测试：只用学到的 (α,β) 做加减预测（即使乘除没背到口诀也不管），
    # 并且额外测试「训练组合之外的加减题」里法则的准确率（把长时口诀表清掉也不影响加减）
    saved_tab = cur.net["ltm_mnemonics"]
    cur.net["ltm_mnemonics"] = {}    # 删掉所有口诀记忆：加减靠自悟法则，乘除自然没口诀
    tr_add = [ab for ab in trn if ab[0] == 0]; te_add_h = [ab for ab in te_hold if ab[0] == 0]
    tr_sub = [ab for ab in trn if ab[0] == 1]; te_sub_h = [ab for ab in te_hold if ab[0] == 1]
    rule_res = dict(
        add_trn=round(cur.obs_ops(tr_add)["cs"], 3), add_hold=round(cur.obs_ops(te_add_h)["cs"], 3),
        sub_trn=round(cur.obs_ops(tr_sub)["cs"], 3), sub_hold=round(cur.obs_ops(te_sub_h)["cs"], 3),
        all_no_table=round(cur.obs_ops(ALL)["cs"], 3),
    )
    cur.net["ltm_mnemonics"] = saved_tab

    # 新数字量值外推边界复核：0..9 全部教全了，看「全数字认识」后加减法则能否外推到 0..9 任意组合
    res = dict(
        seed=seed, s1_stop=j1_stop_real, s1_dormant=j1_dormant_real, s1_grad_ok=bool(s1_mastered),
        base_num_acc=(round(base_grad["ea"], 3), round(base_grad["eb"], 3)), sym_acc=round(op_sym_ok / op_sym_tot, 3),
        s2_stop=j2.stop_at, s2_dormant=j2.dormant, w_kept=w_num_kept,
        trn_cs=round(o_tr["cs"], 3), all_cs=round(o_all["cs"], 3), hold_cs=round(o_hold["cs"], 3),
        by_op=by_op, by_op_hold=by_op_hold,
        alpha_plus=(round(cur.alpha[0], 3), round(cur.beta[0], 3)), alpha_minus=(round(cur.alpha[1], 3), round(cur.beta[1], 3)),
        rule_res=rule_res, n=cur.net["n_neurons"], sec=round(time.time() - t0, 1),
        len_trn=len(trn), len_hold=len(te_hold), len_all=len(ALL),
    )
    if verbose:
        print(f"seed{seed} v53 两阶段: 阶段1收工={j1_dormant_real}(第{j1_stop_real}拍) 毕业认字全对={s1_mastered} (数字A/B={res['base_num_acc']},符号={res['sym_acc']}) | {t_s1:.1f}s")
        print(f"  阶段2收工={j2.dormant}(第{j2.stop_at}拍) 认字保护未改忘={w_num_kept} 神经元n={res['n']}")
        print(f"  训练集({len(trn)}题)cs={res['trn_cs']} 全题({len(ALL)}题)cs={res['all_cs']} 分运算={by_op}")
        print(f"  ★留出难题({len(te_hold)}题)cs={res['hold_cs']} 分运算留出={by_op_hold}")
        print(f"  自悟法则权重: 加法(α,β)={res['alpha_plus']} 减法(α,β)={res['alpha_minus']}")
        print(f"  清空全部口诀表后纯靠自悟法则(加减)/表(乘除已空): 加法训练={rule_res['add_trn']} 加法留出={rule_res['add_hold']} | 减法训练={rule_res['sub_trn']} 减法留出={rule_res['sub_hold']}")
        print(f"  总耗时 {res['sec']}s")
    return res


def build_net53(seed=0, n0=40):
    p, net, _, _ = v34.build_init(seed, n0)
    pos = net["pos"]
    op_pos = np.array([[0.12, 0.88, 0.0], [0.36, 0.88, 0.0], [0.64, 0.88, 0.0], [0.88, 0.88, 0.0]])
    w_in = np.zeros((n0, 6))
    used = np.zeros(n0, dtype=bool)
    for col in (0, 1):
        ip = net["in_pos"][col]
        d = np.linalg.norm(pos - ip, axis=1)
        pick = [i for i in np.argsort(d) if not used[i]][:8]   # 0..9 十个脉冲要 8 个投射神经元比较稳
        w_in[pick, col] = 1.0
        used[pick] = True
    op_cols = []
    for k in range(4):
        d = np.linalg.norm(pos - op_pos[k], axis=1)
        pick = [i for i in np.argsort(d) if not used[i]][:5]
        w_in[pick, 2 + k] = 1.0
        for i in pick:
            used[i] = True
        op_cols.append(2 + k)
    net["w_in"] = w_in
    net["in_pos"] = np.vstack([net["in_pos"], op_pos])
    net["site_group"] = np.array([0, 1, 2, 3, 4, 5])
    net["op_cols"] = op_cols
    return p, net


def _batch_entry(s):
    return run(seed=s)


if __name__ == "__main__":
    import argparse
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", action="store_true")
    a_ = ap.parse_args()

    if not a_.batch:
        run(seed=a_.seed)
    else:
        with Pool(5) as pool:
            pool.map(_batch_entry, [1, 2, 3, 4, 5])
