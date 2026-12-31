# -*- coding: utf-8 -*-
"""
GrowPulse（发育式脉冲网络原型底座）公开精选实验 · 一键复现脚本
================================================================
只依赖 Python 标准库 + numpy（无需 PyTorch、无需下载任何数据集）。
建议在普通 PC 上串行运行，全程约 2~8 分钟（取决于 CPU 与机器负载）。

运行方式：
    cd code 所在项目的根目录
    python run_reproduce.py

所有结果同时打印到屏幕并写入 results/reproduce_log.txt，便于核对。
"""
from __future__ import annotations
import os
import sys
import io
import time
import contextlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE_DIR = ROOT / "code"
sys.path.insert(0, str(CODE_DIR))

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
LOG_LINES = []


def log(text=""):
    print(text, flush=True)
    LOG_LINES.append(text)


def run_capture(fn, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(**kwargs)
    out = buf.getvalue().strip()
    last_line = out.splitlines()[-1] if out else "(no stdout)"
    return r, last_line, out


def main():
    t_all = time.time()
    log("GrowPulse 公开精选实验一键复现（纯 numpy，无外部数据集）")
    log("=" * 76)

    # ---------- 实验 1：输入投射自生长（验证「输入通道过窄」瓶颈法则 F1） ----------
    log("\n【实验 1】输入投射自生长（对应法则：入口瓶颈；脚本 math_v41_grow_input.py）")
    import math_v41_grow_input as v41
    log("  i.i.d.（训练全组合）与留出（训练只给 a+b<=3，测和 4~6），k_new_in=4，3 种子：")
    for hold in (None, "sum3"):
        for s in (0, 1, 2):
            _, last, _ = run_capture(v41.main, seed=s, n0=24, cycles=80, k_new_in=4, hold=hold, verbose=True)
            log(f"  hold={hold}: {last}")

    # ---------- 实验 2：重读题目+草稿的自纠错（作者提出的方案 F3） ----------
    log("\n【实验 2】重读题目+草稿的错误解耦与自纠错（法则：自纠错需错误解耦；脚本 math_v39_reread_draft.py）")
    import math_v39_reread_draft as v39
    for s in (0, 1, 2):
        _, last, _ = run_capture(v39.main, seed=s, cycles=80, verbose=True)
        log(f"  seed{s}: {last}")

    # ---------- 实验 3：短时记忆保持到收工（核心对照 20/20 vs 无收工） ----------
    log("\n【实验 3】短时记忆持续保持与「达标收工」（法则 F8；脚本 math_v49_stm_until_done.py）")
    import math_v49_stm_until_done as v49
    for mode in ("full", "no_stop"):
        holds = []
        stops = []
        for s in (10, 11, 21, 0, 1, 2, 12, 20):   # 8 颗极苛刻条件种子（n0=16、训练只给a+b<=3、25拍预算）
            r = v49.main(seed=s, n0=16, steps=25, weak=True, hold="sum3", mode=mode, verbose=False)
            holds.append(r["hold"]); stops.append(r["stop_step"])
        log(f"  模式 {mode:8s}: 8 颗种子真留出 4-6 exact = {holds} | 满分数 {sum(h >= 0.99 for h in holds)}/8 | 收工步 {stops}")

    # ---------- 实验 4：不借公式、自学习的判决器 ----------
    log("\n【实验 4】不借外部公式的自学习判决器（法则 F5；脚本 math_v47_self_judge.py）")
    import math_v47_self_judge as v47
    for s in (0, 1, 2):
        r = v47.main(seed=s, weak=True, hold="sum3", steps=60, verbose=False)
        log(f"  弱起始留出 seed{s}: 全题自解={r['cs_all']:.2f} 留出4-6自解={r['hold']:.2f} 接触点={r['sites']} 动作分布={r['dist']}")

    # ---------- 实验 5：先教全数字和符号，再自悟加减法则（王牌：自悟法则） ----------
    log("\n【实验 5】先认全数字符号再学四则，自悟加减计算法则（脚本 math_v53_first_numbers.py）")
    import math_v53_first_numbers as v53
    for s in (0, 1, 2):
        r = v53.run(seed=s, verbose=False)
        log(f"  seed{s}: 认字全对毕业={r['s1_grad_ok']}(第{r['s1_stop']}拍) 四则自收工={r['s2_dormant']}(第{r['s2_stop']}拍) "
            f"全题287={r['all_cs']:.3f} 留出87={r['hold_cs']:.3f} | 自悟加法(α,β)={tuple(round(float(x),3) for x in r['alpha_plus'])} "
            f"自悟减法(α,β)={tuple(round(float(x),3) for x in r['alpha_minus'])} | 清空口诀后纯法则加/减留出={r['rule_res']['add_hold']:.2f}/{r['rule_res']['sub_hold']:.2f}")

    log("\n" + "=" * 76)
    log(f"全部完成，总耗时 {time.time() - t_all:.1f} 秒。日志已保存至 results/reproduce_log.txt")
    (RESULTS_DIR / "reproduce_log.txt").write_text("\n".join(LOG_LINES) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
