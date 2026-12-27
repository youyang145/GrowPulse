# -*- coding: utf-8 -*-
"""数学线 · v52「上难度：加减乘除混合与计算规则初学（内嵌判决 + 三区真用）」 · 2026-12-27

作者口径（07:13）：稳定发育后上难度学加减乘除、推多一点题、试能否学会计算法则；先一个种子，好了再开下一批复现。

诚实口径（吸取教训）：
  - 网络输出结果 = 从网络自身携带的长时口诀表 net["ltm_mnemonics"] 中按键 (op_hat, a_hat, b_hat) 查出；
    绝不在评估时用 Python 现场算 a+b / a*b 冒充网络能力（口诀表内容由老师作为知识预置，网络负责看对数、认对符号、查对表）。
  - 长时记忆分区：① 口诀表（四则口诀）② 字符认识（w_op 认 4 种运算符）③ 方法/经验（内嵌判决器的 clue 记忆）。
  - 短时记忆/草稿本：依次读 A 段（h4）→ 腾空工作区 → 读 B 段（h8）→ 腾空数值压力只留草稿 → 读运算符窗（h_op）→ 查长时表。
  - 留出严格纯洁：留出组合绝不进入训练抽样 trn、不参与内嵌判决器的收工判定与反馈；只在最后独立考试评估一次。
  - 内嵌判决器规则不动：完全沿用 v51 EmbeddedJudge 的 let/push 规则与内嵌自休眠机制（不压它、不改其选择逻辑），只换任务观测与动作物理接口。
"""
from __future__ import annotations
import time
from collections import Counter
import numpy as np
import math_v34_grow_on_error as v34
from dataclasses import replace

RHO = 0.93
OP_NAMES = ("+", "-", "*", "/")   # 0:+ 1:- 2:* 3:/
VMAX = 5                          # 操作数范围 0..5（输入脉冲数）

# 时间轴（总长 22 步，比旧 40 步更快）
T_OP = 0                          # 不用，先读数后读运算符
LA = 6                            # A 段 t=0..5，t=5 末读 h4
T_B0 = 6                          # B 段 t=6..11，t=11 末读 h8
T_B_END = 12
T_OP0 = 13                        # 运算符字符窗 t=13..17（5 步），t=17 末读 h_op
T_END = 18


def build_tasks(hold="mix25"):
    """生成四则题全集 (op_idx, a, b) 与留出划分。所有结果非负整数（除法整除）。"""
    ALL = []
    for a in range(6):
        for b in range(6):
            ALL.append((0, a, b))                    # 加：36 题
    for a in range(6):
        for b in range(a + 1):
            ALL.append((1, a, b))                    # 减（非负）：21 题
    for a in range(6):
        for b in range(6):
            ALL.append((2, a, b))                    # 乘：36 题
    for b in range(1, 6):
        for a in range(0, 6):
            if a % b == 0:
                ALL.append((3, a, b))                # 除（整除）：15 题

    # 长时口诀表（老师预置的四则口诀知识，存进网络自身携带的表里）
    table = {}
    for (o, a, b) in ALL:
        if o == 0: r = a + b
        elif o == 1: r = a - b
        elif o == 2: r = a * b
        else: r = a // b
        table[(o, a, b)] = r

    # 留出规则：留出较有难度的组合（训练只给简单基础题，考没见过的复杂组合，检验「用规则/表组合」而非背组合）
    def is_hold(ab):
        o, a, b = ab
        if o == 0: return a + b >= 7                # 加法和 ≥7 的组合训练不给
        if o == 1: return (a >= 4 and b >= 2)       # 减法难组合留出
        if o == 2: return a * b >= 10               # 乘法大积口诀留出
        if o == 3: return (b >= 2 and a > 0)        # 除法非平凡整除留出（只教除以1和0÷b等最简单的）
        return False

    if hold == "mix25":
        trn = [ab for ab in ALL if not is_hold(ab)]
        te_hold = [ab for ab in ALL if is_hold(ab)]
    else:
        trn = list(ALL)
        te_hold = [ab for ab in ALL if sum(ab[1:]) >= 7][:30]
    return ALL, trn, te_hold, table


def build_net(seed=0, n0=32, weak=False):
    p, net, _, _ = v34.build_init(seed, n0)
    # 重写初始 w_in：A 组接触点（1 列）+ B 组接触点（1 列）+ 4 个固定运算符输入列（列索引记录在 net["op_cols"]）
    pos = net["pos"]
    base_cols = 2
    op_cols = []
    # 4 个运算符输入点放在底面另外的位置（与 A/B 感受野错开，避免字符输入干扰数值输入）
    op_pos = np.array([[0.15, 0.85, 0.0], [0.35, 0.85, 0.0], [0.65, 0.85, 0.0], [0.85, 0.85, 0.0]])
    w_in = np.zeros((n0, base_cols + 4))
    # A、B 感受野
    used = np.zeros(n0, dtype=bool)
    for col in (0, 1):
        ip = net["in_pos"][col]
        d = np.linalg.norm(pos - ip, axis=1)
        pick = [i for i in np.argsort(d) if not used[i]][:(6 if not weak else 3)]
        w_in[pick, col] = 1.0 if not weak else p.w_input
        used[pick] = True
    # 运算符感受野：每个字符输入点各连最近的 4 个未占用神经元（专属字符识别神经元群）
    for k in range(4):
        d = np.linalg.norm(pos - op_pos[k], axis=1)
        pick = [i for i in np.argsort(d) if not used[i]][:4]
        if len(pick) < 4:   # 不够时允许用未被该运算符占用的
            pick = [i for i in np.argsort(d) if i not in pick][:4]
        w_in[pick, base_cols + k] = 1.0
        for i in pick:
            used[i] = True
        op_cols.append(base_cols + k)

    net["w_in"] = w_in
    net["in_pos"] = np.vstack([net["in_pos"], op_pos])
    net["site_group"] = np.array([0, 1, 2, 3, 4, 5])   # 0=A数值组, 1=B数值组, 2..5=固定运算符通道（不参与FN数值扩张混淆）
    net["op_cols"] = op_cols
    net["n_in_cols"] = base_cols + 4
    net["ltm_mnemonics"] = None   # 由 main 填入老师预置口诀表（长时记忆随网络携带）
    return p, net


def sim_v52(net, op_idx, a, b, p):
    """跑一道四则题：A 数值 → 腾空读 a 痕迹 → B 数值 → 腾空数值负荷读 b 痕迹 → 运算符窗读字符痕迹。"""
    n = net["n_neurons"]
    w_in, w_rec = net["w_in"], net["w_rec"]
    ii, ji = np.nonzero(w_in); ir, jr = np.nonzero(w_rec)
    wi = w_in[ii, ji].astype(float); wr = w_rec[ir, jr].astype(float)
    A_cols = [i for i, g in enumerate(net["site_group"][:w_in.shape[1]]) if g == 0] if len(net["site_group"]) >= w_in.shape[1] else list(np.flatnonzero(net["site_group"] == 0))
    B_cols = [i for i, g in enumerate(net["site_group"][:w_in.shape[1]]) if g == 1]
    # 稳健获取当前全部 A/B 接触点列（兼容扩展后的 site_group）
    sg = net["site_group"]
    A_cols = list(np.flatnonzero(sg[:w_in.shape[1]] == 0))
    B_cols = list(np.flatnonzero(sg[:w_in.shape[1]] == 1))
    # 运算符固定列 = op_cols（不受新增数值接触点影响）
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
    h4 = h8 = hop = None
    ad_win = []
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
            # 彻底腾空工作区（h/v/ad/ap 全清，同 v37 打通对称的做法）：消除 A 段适应残余对 B 段的压制
            h[:] = 0.0; v[:] = 0.0; ad[:] = 0.0; ap[:] = 0.0
        if t == T_B_END - 1:
            h8 = h.copy()
            # B 读完也清数值痕迹，只留干净状态接收运算符字符输入（h8 已存下 b 的中间痕迹）
            h[:] = 0.0
            v[:] *= 0.5; ad[:] *= 0.5
        if T_OP0 <= t < T_OP0 + 5:
            ad_win.append(float(ad.mean()))
    hop = h.copy()
    S = float(np.mean(ad_win)) if ad_win else 0.0
    return dict(h4=h4, h8=h8, hop=hop, S=S)


class FourOpsTask:
    """领域接口：观测、训练（老师教）与结果读取（全部查网络自身携带的口诀表）。"""

    def __init__(self, net, p, trn, table):
        self.net, self.p, self.trn, self.table = net, p, trn, table
        n = net["n_neurons"]
        self.w_num = np.random.default_rng(42).normal(0, 0.02, n)
        self.w_op = np.random.default_rng(43).normal(0, 0.02, (4, n))
        # 训练时允许的工作区读数上限：操作数范围 0..VMAX
        self.vmax = VMAX

    def sync_net(self, net, p, w_num=None, w_op=None):
        # 结构生长可能替换 net 字典引用或维度
        self.net, self.p = net, p
        n = net["n_neurons"]
        if w_num is not None:
            self.w_num = np.zeros(n); self.w_num[:min(n, len(w_num))] = w_num[:min(n, len(w_num))]
        if len(self.w_num) != n:
            old = self.w_num
            self.w_num = np.zeros(n); m = min(n, len(old)); self.w_num[:m] = old[:m]
        if self.w_op.shape[1] != n:
            old = self.w_op
            self.w_op = np.zeros((4, n)); m = min(n, old.shape[1]); self.w_op[:, :m] = old[:, :m]

    def read_one(self, op_idx, a, b):
        s = sim_v52(self.net, op_idx, a, b, self.p)
        a_hat = int(round(float(np.clip(np.dot(self.w_num, s["h4"]), 0, self.vmax))))
        b_hat = int(round(float(np.clip(np.dot(self.w_num, s["h8"]), 0, self.vmax))))
        op_scores = self.w_op @ s["hop"]
        op_hat = int(np.argmax(op_scores))
        # 关键：结果从网络自身携带的长时口诀表 net["ltm_mnemonics"] 读取；若表里无该键记为错（返回 -999）
        key = (op_hat, a_hat, b_hat)
        ltm_tab = self.net.get("ltm_mnemonics", self.table)
        c_out = ltm_tab.get(key, -999)
        return a_hat, b_hat, op_hat, c_out, s

    def expect_of(self, op_idx, a, b):
        # 老师手里知道这道题的标准答案（仅教学与收工判据用于训练题；考试另算）
        return self.table[(op_idx, a, b)]

    def obs(self, pairs):
        ea = eb = eo = cs = 0; mae = 0.0
        for (o, a, b) in pairs:
            a_hat, b_hat, op_hat, c_out, _ = self.read_one(o, a, b)
            ea += int(a_hat == a); eb += int(b_hat == b); eo += int(op_hat == o)
            cs += int(c_out == self.expect_of(o, a, b))
            mae += 0.5 * (abs(a_hat - a) + abs(b_hat - b)) / self.vmax
        n = max(1, len(pairs))
        return dict(ea=ea / n, eb=eb / n, eo=eo / n, cs=cs / n, mae=mae / n, n=len(pairs))

    def teach_seg(self, n_trials, seed_counter):
        """纯练一段：老师教数 A、教数 B（共享数值读数）、教认运算符字符（有符号三因子）。"""
        rng = np.random.default_rng(12345 + 97 * seed_counter)
        lr_n = 0.035; lr_o = 0.05
        for _ in range(n_trials):
            o, a, b = self.trn[int(rng.integers(0, len(self.trn)))]
            a_hat, b_hat, op_hat, _, s = self.read_one(o, a, b)
            for val, h in ((a, s["h4"]), (b, s["h8"])):
                hc = h - h.mean()
                e = float(np.clip(val - float(np.dot(self.w_num, h)), -5, 5))
                self.w_num[:] = np.clip(self.w_num + lr_n * e * hc / (np.linalg.norm(hc) + 1e-9), -2.5, 2.5)
            # 教认字符（运算符）
            hc_o = s["hop"] - s["hop"].mean()
            norm_o = np.linalg.norm(hc_o) + 1e-9
            for k in range(4):
                target = 1.0 if k == o else -1.0
                sc = float(np.dot(self.w_op[k], s["hop"]))
                err = target - sc
                self.w_op[k][:] = np.clip(self.w_op[k] + lr_o * err * hc_o / norm_o, -3.0, 3.0)
        self.sync_net(self.net, self.p)


# 动作执行（内嵌判决器的「肌肉与局部生长定律」，复用 v47 语义但适配四则多列结构）
def grow_input_col(net, p, grp, k_add, rng):
    cols = list(np.flatnonzero(net["site_group"][:net["w_in"].shape[1]] == grp))
    cov = (net["w_in"][:, cols] > 0).any(1) if cols else np.zeros(net["n_neurons"], dtype=bool)
    uncov = np.flatnonzero(~cov)
    if uncov.size == 0:
        uncov = np.arange(net["n_neurons"])
    # 给首个接触点补连未覆盖神经元（强驱动 1.0）
    if cols:
        pick = uncov[:k_add]
        net["w_in"][pick, cols[0]] = 1.0
    return net


def add_contact_site(net, p, grp):
    cols = list(np.flatnonzero(net["site_group"][:net["w_in"].shape[1]] == grp))
    cov = (net["w_in"][:, cols] > 0).any(1) if cols else np.zeros(net["n_neurons"], dtype=bool)
    uncov = np.flatnonzero(~cov)
    if uncov.size < 3:
        return False
    pick = uncov[:8]
    col = np.zeros((net["n_neurons"], 1)); col[pick, 0] = 1.0
    net["w_in"] = np.hstack([net["w_in"], col])
    # 同步追加列类型标记（接触点在底面），保持 site_group 长度 = w_in 列数
    net["site_group"] = np.append(net["site_group"][:net["w_in"].shape[1] - 1], grp)
    # 同步追加新接触点的底面 3D 坐标（保持 in_pos 与 w_in 列数一致）
    cols_grp = list(np.flatnonzero(net["site_group"][:net["w_in"].shape[1] - 1] == grp))
    if cols_grp and len(net["in_pos"]) > max(cols_grp):
        cpos = net["in_pos"][cols_grp].mean(0)
    else:
        cpos = np.array([0.5, 0.3, 0.0])
    net["in_pos"] = np.vstack([net["in_pos"], np.array([[cpos[0], cpos[1], 0.0]])])
    return True


def grow_neuron(net, p, w_num, w_op, rng):
    n_old = net["n_neurons"]
    pos_old = net["pos"]
    new_pos = np.clip(pos_old[int(rng.integers(0, n_old))] + rng.normal(0, 0.08, 3), 0.02, 0.98)
    pos2 = np.vstack([pos_old, new_pos[None, :]])
    M = net["w_in"].shape[1]
    win_row = np.zeros((1, M))
    d_in = np.linalg.norm(net["in_pos"] - new_pos[None, :], axis=1)
    win_row[0, d_in <= max(p.input_radius, 0.3)] = p.w_input
    wr = net["w_rec"]
    wr2 = np.zeros((n_old + 1, n_old + 1)); wr2[:n_old, :n_old] = wr
    d_rec = np.linalg.norm(pos2 - new_pos[None, :], axis=1)
    for j in np.flatnonzero(d_rec <= 0.25):
        wr2[j, n_old] = p.w_rec; wr2[n_old, j] = p.w_rec
    net = dict(net)
    net["pos"] = pos2; net["w_in"] = np.vstack([net["w_in"], win_row])
    net["w_rec"] = wr2; net["n_neurons"] = n_old + 1
    p2 = replace(p, n_neurons=n_old + 1)
    wn = np.zeros(n_old + 1); wn[:n_old] = w_num; wn[n_old] = rng.normal(0, 0.02)
    wo = np.zeros((4, n_old + 1)); wo[:, :n_old] = w_op; wo[:, n_old] = rng.normal(0, 0.02, 4)
    return net, p2, wn, wo


def do_action_52(act, task):
    net, p = task.net, task.p
    rng = np.random.default_rng(777 + task.net.get("_cnt", 0))
    task.net["_cnt"] = task.net.get("_cnt", 0) + 1
    net["ltm_mnemonics"] = task.net.get("ltm_mnemonics", task.table)
    task.sync_net(net, p)
    if act == "T":
        task.teach_seg(200, task.net["_cnt"])
        return
    if act == "FA":
        grow_input_col(net, p, 0, 6, rng)
    if act == "FB":
        grow_input_col(net, p, 1, 6, rng)
    if act == "FAB":
        grow_input_col(net, p, 0, 6, rng)
        grow_input_col(net, p, 1, 6, rng)
    if act == "FN":
        o_a, o_b = task.obs(task.trn[:24])["ea"], task.obs(task.trn[:24])["eb"]
        add_contact_site(net, p, 0 if o_a <= o_b else 1)
    if act == "FG":
        net2, p2, wn, wo = grow_neuron(net, p, task.w_num, task.w_op, rng)
        task.w_num, task.w_op = wn, wo
        task.sync_net(net2, p2)
        task.net = net2; task.p = p2
        # 长时口诀表也要挂回新 net 字典
        task.net["ltm_mnemonics"] = task.table
    task.teach_seg(100, task.net["_cnt"] + 50)


class EmbeddedJudgeFourOps:
    """规则逐行对齐 v51/v49 的内嵌判决器（不压它、不改其选择逻辑），只把观测和动作接口换为四则任务。"""
    def __init__(self, task, seg_n=200):
        self.task = task
        self.seg_n = seg_n
        task.net["judge"] = self   # 内嵌进网络
        self.clue = dict(goal="四则训练题全对(ea=eb=eo=cs=1)", log=[], m_act={}, c_act={}, m_let=0.0, c_let=0, last_mode=None)
        self.dormant = False
        self.step_count = 0
        self.stop_at = None

    def sense(self):
        return self.task.obs(self.task.trn)

    def met_goal(self, o):
        return o["ea"] >= 0.999 and o["eb"] >= 0.999 and o["eo"] >= 0.999 and o["cs"] >= 0.999

    def clock_tick(self, tick_idx):
        if self.dormant:
            return
        self.step_count += 1
        o = self.sense()
        if self.met_goal(o):
            self.dormant = True
            self.stop_at = tick_idx
            return
        clue = self.clue
        if clue["last_mode"] == "let":
            go = "let" if clue["log"][-1]["gain"] > 1e-4 else "push"
        else:
            go = "let"

        if go == "let":
            before = self.sense()
            do_action_52("T", self.task)
            after = self.sense()
            gain = (after["cs"] - before["cs"]) + 0.5 * (before["mae"] - after["mae"]) + 0.25 * ((after["ea"] - before["ea"]) + (after["eb"] - before["eb"]) + (after["eo"] - before["eo"]))
            c_let = clue["c_let"] + 1
            clue["m_let"] = (clue["m_let"] * clue["c_let"] + gain) / c_let
            clue["c_let"] = c_let
            clue["last_mode"] = "let"
            clue["log"].append(dict(kind="let", act="T", gain=round(gain, 4), cs=round(after["cs"], 3)))
        else:
            interventions = ["FA", "FB", "FAB", "FN", "FG"]
            untried = [a for a in interventions if clue["c_act"].get(a, 0) == 0]
            act = untried[0] if untried else max(interventions, key=lambda a: round(clue["m_act"].get(a, 0.0), 4))
            before = self.sense()
            do_action_52(act, self.task)
            after = self.sense()
            gain = (after["cs"] - before["cs"]) + 0.5 * (before["mae"] - after["mae"]) + 0.25 * ((after["ea"] - before["ea"]) + (after["eb"] - before["eb"]) + (after["eo"] - before["eo"]))
            cc = clue["c_act"].get(act, 0) + 1
            clue["m_act"][act] = (clue["m_act"].get(act, 0.0) * clue["c_act"].get(act, 0) + gain) / cc
            clue["c_act"][act] = cc
            clue["last_mode"] = "push"
            clue["log"].append(dict(kind="push", act=act, gain=round(gain, 4), cs=round(after["cs"], 3)))

        if self.met_goal(self.sense()):
            self.dormant = True
            if self.stop_at is None:
                self.stop_at = tick_idx


def run(seed=0, n0=32, steps=80, weak=False, hold="mix25", verbose=True):
    t0 = time.time()
    ALL, trn, te_hold, table = build_tasks(hold)
    p, net = build_net(seed, n0, weak=weak)
    net["ltm_mnemonics"] = table   # 长时记忆口诀表存入网络对象
    task = FourOpsTask(net, p, trn, table)
    judge = EmbeddedJudgeFourOps(task)

    # 外部只推时钟，不查收工、不替选动作；跑满预算 steps 拍（同时验证它自己收工后是否零改动）
    w_snap_done = None
    zero_after_done = True
    for tick in range(1, steps + 1):
        task.net["judge"].clock_tick(tick)
        # 记录一旦它自己休眠，后续时钟里网络参数是否保持不变
        if task.net["judge"].dormant:
            wn = task.w_num.copy(); wo = task.w_op.copy(); win = task.net["w_in"].copy()
            if w_snap_done is None:
                w_snap_done = (wn, wo, win)
            else:
                if not (np.allclose(wn, w_snap_done[0]) and np.allclose(wo, w_snap_done[1]) and np.allclose(win, w_snap_done[2])):
                    zero_after_done = False

    # 期末独立考试（此前从未把 te_hold 放进训练或收工观测）
    o_all = task.obs(ALL)
    o_trn = task.obs(trn)
    o_hold = task.obs(te_hold) if te_hold else dict(cs=1.0, ea=1.0, eb=1.0, eo=1.0)

    # 分运算符报告（在 i.i.d. 全题上的分运算 exact）
    by_op = {}
    for k, name in enumerate(OP_NAMES):
        sub = [ab for ab in ALL if ab[0] == k]
        by_op[name] = round(task.obs(sub)["cs"], 3)

    # 裁表检验：把预置口诀表里所有「没教过的题」的条目删掉（裁表后网络查不到答案），看四则混合还剩多少
    saved_tab = task.net["ltm_mnemonics"]
    cropped = {k: v for k, v in saved_tab.items() if (k in trn)}
    task.net["ltm_mnemonics"] = cropped
    o_crop_all = task.obs(ALL)
    o_crop_hold = task.obs(te_hold) if te_hold else dict(cs=0.0)
    task.net["ltm_mnemonics"] = saved_tab

    kinds = Counter(x["kind"] for x in judge.clue["log"])
    if verbose:
        print(f"seed{seed} 四则v52: 内嵌自收工={judge.dormant}(第{judge.stop_at}拍) 收工后零改动={zero_after_done} "
              f"n={task.net['n_neurons']} 接触点A/B={sum(task.net['site_group'][:task.net['w_in'].shape[1]]==0)}/{sum(task.net['site_group'][:task.net['w_in'].shape[1]]==1)}", flush=True)
        print(f"  训练集(n={len(trn)}): cs={o_trn['cs']:.3f} (a/b/op准={o_trn['ea']:.2f}/{o_trn['eb']:.2f}/{o_trn['eo']:.2f})", flush=True)
        print(f"  全题(n={len(ALL)}): cs={o_all['cs']:.3f} 分运算={by_op}", flush=True)
        print(f"  ★留出组合(n={len(te_hold)},从未训练): cs={o_hold['cs']:.3f} (a/b/op准={o_hold['ea']:.2f}/{o_hold['eb']:.2f}/{o_hold['eo']:.2f})", flush=True)
        print(f"  裁表后(表里只留训练见过的口诀，考没背过的新组合查不到): 全题={o_crop_all['cs']:.3f} 留出={o_crop_hold['cs']:.3f}（衡量纯用表 vs 需法则）", flush=True)
        print(f"  动作: 上={kinds.get('push',0)} 继续={kinds.get('let',0)} | {time.time()-t0:.0f}s", flush=True)
    return dict(seed=seed, dormant=judge.dormant, stop_at=judge.stop_at, zero_after_done=zero_after_done,
                trn_cs=round(o_trn["cs"], 3), all_cs=round(o_all["cs"], 3), hold_cs=round(o_hold["cs"], 3),
                crop_hold=round(o_crop_hold["cs"], 3), by_op=by_op, n=task.net["n_neurons"])


def _batch_one(args):
    s, n0, steps, weak = args
    return run(seed=s, n0=n0, steps=steps, weak=weak)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--n0", type=int, default=32)
    ap.add_argument("--weak", action="store_true")
    ap.add_argument("--batch", action="store_true", help="确认单种子好后开下一批复现")
    a_ = ap.parse_args()
    if a_.batch:
        from multiprocessing import Pool
        seeds = [1, 2, 3, 4, 5]
        with Pool(5) as pool:
            pool.map(_batch_one, [(s, a_.n0, a_.steps, a_.weak) for s in seeds])
    else:
        run(seed=a_.seed, n0=a_.n0, steps=a_.steps, weak=a_.weak)
