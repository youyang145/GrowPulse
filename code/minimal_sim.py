# -*- coding: utf-8 -*-
"""发育遮蔽 v0.1：最小遮蔽仿真器（单文件）

作者方案：《遮蔽驱动的层级识别与地基定位》第三、四、十三节。
本文件只做最小单元（2–3 个神经元）的 6 组第一轮：
    全基线 + 单独遮蔽 R1 / R2 / R3 / R4 / R5

运行（Python 3.12，已装 NumPy + Matplotlib）：
    python -X utf8 minimal_sim.py --out ../结果/v0.1 --n-seeds 100 --seed-start 1000

规则落地方式见 ../../实验卡_v0.1.md（正式运行前冻结）。
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MASKS = ("R1", "R2", "R3", "R4", "R5")
GROUPS = ("baseline",) + MASKS
NEURONS = ("A", "B", "C")
N_IDX = {name: i for i, name in enumerate(NEURONS)}
UNIT_TYPES = {"S": "源", "A": "中继", "B": "中继", "C": "输出"}
EDGES = (("S", "A"), ("S", "B"), ("S", "C"), ("A", "B"), ("A", "C"), ("B", "C"))
COMPAT = {
    ("源", "中继"): 1.0,
    ("源", "输出"): 0.3,
    ("中继", "中继"): 0.6,
    ("中继", "输出"): 1.0,
}
GROUP_LABELS = {
    "baseline": "全基线",
    "R1": "遮蔽 R1（阈值→线性）",
    "R2": "遮蔽 R2（概率→确定）",
    "R3": "遮蔽 R3（兼容→随机）",
    "R4": "遮蔽 R4（修剪→不剪）",
    "R5": "遮蔽 R5（稳定→静态）",
}
EPS = 1e-12
BOOT_SEED = 2026121999


@dataclass(frozen=True)
class Params:
    # 动力学与规则参数【补】
    w0: float = 0.45          # 形成连接的初始权重
    theta: float = 0.75       # R1 阈值
    lam: float = 0.8          # 膜电位保留（leak）
    v_reset: float = 0.0      # 发放后重置
    p_release: float = 0.7    # R2 基线的释放概率
    p_low: float = 0.05       # R3 兼容性布线的最低形成概率
    p_high: float = 0.95      # R3 兼容性布线的最高形成概率
    w_max: float = 1.0        # R5 权重上限
    eta: float = 0.02         # R5 每次“被使用”后的权重增量
    u_prune: int = 2          # R4 修剪：使用次数 < u_prune 的连接被剪掉
    # 时间与刺激【补】
    t_dev: int = 200          # 发育期步数
    t_probe: int = 120        # 探测期步数（冻结权重与结构）
    p_dev_source: float = 0.35
    p_probe_source: float = 0.30
    dev_seed: int = 2026121901
    probe_seed: int = 2026121902


# --------------------------------------------------------------------------
# 结构：类型标签、兼容性、布线概率
# --------------------------------------------------------------------------

def _compat_vector() -> np.ndarray:
    return np.array(
        [COMPAT[(UNIT_TYPES[u], UNIT_TYPES[v])] for u, v in EDGES], dtype=float
    )


def candidate_edges() -> list[dict]:
    """给实验卡/报告用的候选连接清单。"""
    probs = wire_probs(masked=False)
    return [
        {
            "edge": f"{u}→{v}",
            "type": f"{UNIT_TYPES[u]}→{UNIT_TYPES[v]}",
            "compat": float(_compat_vector()[i]),
            "p_baseline": float(probs[i]),
            "p_random": float(wire_probs(masked=True)[i]),
        }
        for i, (u, v) in enumerate(EDGES)
    ]


def wire_probs(masked: bool = False, params: Params | None = None) -> np.ndarray:
    """R3：兼容性布线概率；masked 时所有候选边同一随机概率。"""
    p = params or Params()
    base = p.p_low + (p.p_high - p.p_low) * _compat_vector()
    if masked:
        return np.full(len(EDGES), float(base.mean()))
    return base


def source_trains(params: Params) -> tuple[np.ndarray, np.ndarray]:
    """固定的发育期 / 探测期输入源脉冲序列（所有组、所有种子共用）。"""
    dev = np.random.default_rng(params.dev_seed).random(params.t_dev) < params.p_dev_source
    probe = np.random.default_rng(params.probe_seed).random(params.t_probe) < params.p_probe_source
    return dev.astype(float), probe.astype(float)


# --------------------------------------------------------------------------
# 一次运行：给定种子与遮蔽（None=全基线）
# --------------------------------------------------------------------------

def run_one(seed: int, mask: str | None = None, params: Params | None = None) -> dict:
    """跑一个种子、一个组。mask 取 None 或 MASKS 之一。"""
    if mask is not None and mask not in MASKS:
        raise ValueError(f"未知遮蔽：{mask!r}")
    p = params or Params()
    rng = np.random.default_rng(seed)
    n_edges = len(EDGES)

    # 随机数在所有组里按同一顺序预生成（同种子 = 同一批随机性）
    wired = rng.random(n_edges) < wire_probs(masked=(mask == "R3"), params=p)
    dev_u = rng.random((p.t_dev, n_edges))
    probe_u = rng.random((p.t_probe, n_edges))
    dev_src, probe_src = source_trains(p)

    present = wired.copy()
    w = np.where(present, p.w0, 0.0)
    use_count = np.zeros(n_edges)

    # ---------------- 发育期 ----------------
    v = np.zeros(3)
    a = np.zeros(3)
    dev_spikes = None if mask == "R1" else np.zeros(3)

    for t in range(p.t_dev):
        act = {
            "S": float(dev_src[t]),
            "A": float(a[0]),
            "B": float(a[1]),
            "C": float(a[2]),
        }
        gates = np.zeros(n_edges, dtype=bool)
        for e, (u, _) in enumerate(EDGES):
            if present[e] and act[u] > EPS:
                if mask == "R2":
                    gates[e] = True
                else:
                    gates[e] = dev_u[t, e] < p.p_release

        drive = np.zeros(3)
        for e, (u, vv) in enumerate(EDGES):
            if present[e] and gates[e]:
                drive[N_IDX[vv]] += w[e] * act[u]

        v_new = p.lam * v + drive
        if mask == "R1":
            # 线性传递：没有阈值、没有全或无、没有发放重置
            a_new = v_new.copy()
            v = v_new
        else:
            fired = v_new >= p.theta
            a_new = fired.astype(float)
            v = np.where(fired, p.v_reset, v_new)
            if dev_spikes is not None:
                dev_spikes += a_new

        # R5：被成功使用（前级有信号、释放通过、后级被激活）就加强
        for e, (u, vv) in enumerate(EDGES):
            if present[e] and gates[e] and act[u] > EPS and a_new[N_IDX[vv]] > EPS:
                use_count[e] += 1.0
                if mask != "R5":
                    w[e] = min(p.w_max, w[e] + p.eta)
        a = a_new

    w_after_dev = w.copy()

    # ---------------- 发育期末 R4 修剪 ----------------
    pruned_mask = np.zeros(n_edges, dtype=bool)
    if mask != "R4":
        victims = present & (use_count < p.u_prune)
        pruned_mask = victims.copy()
        present = present & ~victims
        w[~present] = 0.0

    edges_wired = int(wired.sum())
    edges_after_prune = int(present.sum())

    # ---------------- 探测期（冻结结构 + 冻结权重） ----------------
    v = np.zeros(3)
    a = np.zeros(3)
    curve_v = np.zeros((p.t_probe, 3))
    curve_a = np.zeros((p.t_probe, 3))
    attempts = 0
    successes = 0

    for t in range(p.t_probe):
        act = {
            "S": float(probe_src[t]),
            "A": float(a[0]),
            "B": float(a[1]),
            "C": float(a[2]),
        }
        gates = np.zeros(n_edges, dtype=bool)
        for e, (u, _) in enumerate(EDGES):
            if present[e] and act[u] > EPS:
                attempts += 1
                if mask == "R2":
                    gates[e] = True
                else:
                    gates[e] = probe_u[t, e] < p.p_release
                if gates[e]:
                    successes += 1

        drive = np.zeros(3)
        for e, (u, vv) in enumerate(EDGES):
            if present[e] and gates[e]:
                drive[N_IDX[vv]] += w[e] * act[u]

        v_new = p.lam * v + drive
        curve_v[t] = v_new  # 阈值判定前（峰值）膜电位；线性模式下等于状态 v
        if mask == "R1":
            a_new = v_new.copy()
            v = v_new
        else:
            fired = v_new >= p.theta
            a_new = fired.astype(float)
            v = np.where(fired, p.v_reset, v_new)
        curve_a[t] = a_new
        a = a_new

    out_c = curve_a[:, 2]
    if mask == "R1":
        neuron_spike_counts = None
        output_spikes = None
    else:
        neuron_spike_counts = [int(round(x)) for x in curve_a.sum(axis=0)]
        output_spikes = int(neuron_spike_counts[2])

    return {
        "seed": int(seed),
        "mask": mask or "baseline",
        "edges_wired": edges_wired,
        "edges_after_prune": edges_after_prune,
        "pruned_edges": edges_wired - edges_after_prune,
        "wired": wired.astype(int).tolist(),
        "present_after_prune": present.astype(int).tolist(),
        "weights_after_dev": w_after_dev.astype(float).tolist(),
        "w_final": w.astype(float).tolist(),
        "use_count": use_count.astype(float).tolist(),
        "dev_spikes": None if dev_spikes is None else dev_spikes.astype(int).tolist(),
        "neuron_spike_counts": neuron_spike_counts,
        "output_spikes": output_spikes,
        "output_signal_total": float(out_c.sum()),
        "output_peak_signal": float(out_c.max()),
        "output_peak_v": float(curve_v[:, 2].max()),
        "transmission_attempts": int(attempts),
        "transmission_successes": int(successes),
        "transmission_success_rate": (successes / attempts) if attempts else None,
        "curve_v": curve_v,
        "curve_a": curve_a,
    }


def baseline_criteria(result: dict) -> dict:
    """方案第三节的五条基线判据（只看阈值发放组，即除 R1 遮蔽外的组）。"""
    if result["neuron_spike_counts"] is None:
        raise ValueError("baseline_criteria 只用于阈值发放组")
    wired = np.asarray(result["wired"], dtype=int)
    compat = _compat_vector()
    crit = {
        "能形成": bool(wired.sum() >= 1),
        "能连上": bool(np.any((wired == 1) & (compat >= 0.6))),
        "能发放": bool(any(c > 0 for c in result["neuron_spike_counts"])),
        "能传过去": bool(result["transmission_successes"] >= 1),
        "有响应": bool((result["output_spikes"] or 0) >= 1),
    }
    crit["全过"] = bool(all(crit.values()))
    return crit


def baseline_criteria_rates(rows: list[dict]) -> dict:
    base = [r for r in rows if r["mask"] == "baseline"]
    out = {}
    for k in ("能形成", "能连上", "能发放", "能传过去", "有响应", "全过"):
        out[k] = float(np.mean([baseline_criteria(r)[k] for r in base]))
    return out


def run_experiment(n_seeds: int = 100, seed_start: int = 1000,
                   params: Params | None = None) -> list[dict]:
    rows = []
    for seed in range(seed_start, seed_start + n_seeds):
        for mask in (None, *MASKS):
            rows.append(run_one(seed, mask, params))
    return rows


# --------------------------------------------------------------------------
# 汇总：配对差 vs 全基线（同种子）
# --------------------------------------------------------------------------

def bootstrap_ci(values, n_boot: int = 10000, seed: int = BOOT_SEED,
                 alpha: float = 0.05) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return lo, hi


def _sd(values) -> float:
    v = np.asarray(values, dtype=float)
    return float(np.std(v, ddof=1)) if v.size > 1 else 0.0


def summary_rows(rows: list[dict]) -> list[dict]:
    base = {r["seed"]: r for r in rows if r["mask"] == "baseline"}
    out = []
    for mask in GROUPS:
        rs = [r for r in rows if r["mask"] == mask]
        if not rs:
            continue
        wired_counts = np.array([r["edges_wired"] for r in rs], dtype=float)
        pruned = np.array([r["pruned_edges"] for r in rs], dtype=float)
        att = sum(r["transmission_attempts"] for r in rs)
        suc = sum(r["transmission_successes"] for r in rs)
        out_c = [r for r in rs if r["output_spikes"] is not None]
        diff_a, diff_v, diff_rel = [], [], []
        for r in rs:
            b = base[r["seed"]]
            diff_a.append(float(np.mean(np.abs(b["curve_a"][:, 2] - r["curve_a"][:, 2]))))
            diff_v.append(float(np.mean(np.abs(b["curve_v"][:, 2] - r["curve_v"][:, 2]))))
            a_base = float(b["output_spikes"])
            if a_base > 0:
                diff_rel.append(abs(a_base - float(r["output_signal_total"])) / a_base)
        diff_a = np.array(diff_a, dtype=float)
        diff_rel = np.array(diff_rel, dtype=float)
        lo_a, hi_a = bootstrap_ci(diff_a)
        lo_rel, hi_rel = bootstrap_ci(diff_rel)
        prune_rate = float(np.mean([pruned[i] / wired_counts[i]
                                    for i in range(len(rs)) if wired_counts[i] > 0])) if np.any(wired_counts > 0) else float("nan")
        out.append({
            "mask": mask,
            "n_seeds": len(rs),
            "edges_wired_mean": float(wired_counts.mean()),
            "edges_wired_sd": _sd(wired_counts),
            "formation_rate_mean": float(wired_counts.mean() / len(EDGES)),
            "edges_after_prune_mean": float(np.mean([r["edges_after_prune"] for r in rs])),
            "pruned_edges_mean": float(pruned.mean()),
            "prune_rate_mean": prune_rate,
            "transmission_attempts_total": int(att),
            "transmission_successes_total": int(suc),
            "transmission_success_rate_pooled": (suc / att) if att else float("nan"),
            "output_spikes_mean": (float(np.mean([r["output_spikes"] for r in out_c])) if out_c else float("nan")),
            "output_signal_total_mean": float(np.mean([r["output_signal_total"] for r in rs])),
            "curve_diff_a_mean": float(diff_a.mean()),
            "curve_diff_a_sd": _sd(diff_a),
            "curve_diff_a_ci_low": lo_a,
            "curve_diff_a_ci_high": hi_a,
            "curve_diff_a_nonzero_frac": float(np.mean(diff_a > 1e-12)),
            "curve_diff_v_mean": float(np.mean(diff_v)),
            "activity_diff_rel_n": int(diff_rel.size),
            "activity_diff_rel_mean": float(diff_rel.mean()) if diff_rel.size else float("nan"),
            "activity_diff_rel_sd": _sd(diff_rel),
            "activity_diff_rel_ci_low": lo_rel,
            "activity_diff_rel_ci_high": hi_rel,
        })
    return out


def manipulation_checks(rows: list[dict], params: Params | None = None) -> dict:
    p = params or Params()
    checks: dict = {}
    by = {m: [r for r in rows if r["mask"] == m] for m in GROUPS}
    compat = _compat_vector()
    high = [i for i in range(len(EDGES)) if compat[i] >= 1.0 - 1e-12]
    low = [i for i in range(len(EDGES)) if compat[i] < 1.0 - 1e-12]

    # R1：遮蔽组应出现非 0/1 的连续输出
    vals = np.concatenate([r["curve_a"][:, 2] for r in by["R1"]])
    nonbinary = (vals > 1e-12) & (np.abs(vals - np.round(vals)) > 1e-9)
    checks["R1_遮蔽组非0或1输出样本占比"] = float(nonbinary.mean())
    checks["R1_遮蔽组出现连续输出"] = bool(nonbinary.any())
    checks["R1_基线组出现非0或1输出"] = bool(any(
        np.any((r["curve_a"] > 1e-12) & (np.abs(r["curve_a"] - np.round(r["curve_a"])) > 1e-9))
        for r in by["baseline"]))

    # R2：遮蔽组传递成功率必须全 = 1
    r2 = [r for r in by["R2"] if r["transmission_attempts"] > 0]
    rates = [r["transmission_success_rate"] for r in r2]
    checks["R2_遮蔽组有传递尝试的种子数"] = len(r2)
    checks["R2_遮蔽组传递成功率最小值"] = float(min(rates)) if rates else float("nan")
    checks["R2_遮蔽组传递成功率最大值"] = float(max(rates)) if rates else float("nan")
    checks["R2_遮蔽组传递成功率全部为1"] = bool(rates) and all(abs(x - 1.0) < 1e-12 for x in rates)

    # R3：兼容性依赖在遮蔽后应消失
    def hl(mask):
        rs = by[mask]
        wired = np.array([r["wired"] for r in rs], dtype=float)
        return float(wired[:, high].mean()), float(wired[:, low].mean())

    hb, lb = hl("baseline")
    hm, lm = hl("R3")
    checks["R3_基线_高兼容边形成率"] = hb
    checks["R3_基线_低兼容边形成率"] = lb
    checks["R3_基线_高低差"] = hb - lb
    checks["R3_遮蔽_高兼容边形成率"] = hm
    checks["R3_遮蔽_低兼容边形成率"] = lm
    checks["R3_遮蔽_高低差"] = hm - lm

    # R4：遮蔽组一次都不剪；基线有修剪
    checks["R4_遮蔽组修剪总边数"] = int(sum(r["pruned_edges"] for r in by["R4"]))
    checks["R4_基线修剪总边数"] = int(sum(r["pruned_edges"] for r in by["baseline"]))
    checks["R4_基线有种子被修剪"] = bool(any(r["pruned_edges"] > 0 for r in by["baseline"]))

    # R5：遮蔽组权重必须保持 w0；基线有权重增长
    devs = []
    for r in by["R5"]:
        for i, on in enumerate(r["wired"]):
            if on:
                devs.append(abs(r["weights_after_dev"][i] - p.w0))
    checks["R5_遮蔽组权重偏离w0最大值"] = float(max(devs)) if devs else float("nan")
    grow = 0
    for r in by["baseline"]:
        for i, on in enumerate(r["wired"]):
            if on and r["weights_after_dev"][i] > p.w0 + 1e-12:
                grow += 1
    checks["R5_基线权重增长的连接次数"] = grow

    # R5 baseline vs masked weights mean（描述）
    m = [w for r in by["R5"] for i, w in enumerate(r["weights_after_dev"]) if r["wired"][i]]
    b = [w for r in by["baseline"] for i, w in enumerate(r["weights_after_dev"]) if r["wired"][i]]
    checks["R5_遮蔽组已形成边平均权重"] = float(np.mean(m)) if m else float("nan")
    checks["R5_基线已形成边平均权重"] = float(np.mean(b)) if b else float("nan")
    return checks


# --------------------------------------------------------------------------
# 输出：CSV / 曲线 / 图 / 运行记录
# --------------------------------------------------------------------------

PER_SEED_COLUMNS = [
    "seed", "mask", "edges_wired", "edges_after_prune", "pruned_edges",
    "transmission_attempts", "transmission_successes", "transmission_success_rate",
    "output_spikes", "output_signal_total", "output_peak_signal", "output_peak_v",
    "wired", "present_after_prune", "weights_after_dev", "w_final", "use_count",
    "neuron_spike_counts", "dev_spikes",
]


def _join(vals) -> str:
    if vals is None:
        return ""
    return ";".join(f"{float(x):.6g}" for x in vals)


def _flat_row(r: dict) -> dict:
    d = {k: r[k] for k in ("seed", "mask", "edges_wired", "edges_after_prune",
                           "pruned_edges", "transmission_attempts",
                           "transmission_successes", "transmission_success_rate",
                           "output_spikes", "output_signal_total",
                           "output_peak_signal", "output_peak_v")}
    for k in ("wired", "present_after_prune", "weights_after_dev", "w_final",
              "use_count", "neuron_spike_counts", "dev_spikes"):
        d[k] = _join(r[k])
    return d


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})


def _fmt(x, nd=4) -> str:
    if x is None:
        return "—"
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(xf):
        return "—"
    return f"{xf:.{nd}f}"


def save_results(rows: list[dict], out_dir: Path, params: Params | None = None) -> dict:
    p = params or Params()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(out_dir / "per_seed.csv", [_flat_row(r) for r in rows], PER_SEED_COLUMNS)

    summaries = summary_rows(rows)
    s_cols = list(summaries[0].keys())
    _write_csv(out_dir / "summary.csv", summaries, s_cols)

    seeds = sorted({r["seed"] for r in rows})
    curve_a = np.stack([
        np.stack([r["curve_a"] for r in rows if r["mask"] == g]) for g in GROUPS
    ])
    curve_v = np.stack([
        np.stack([r["curve_v"] for r in rows if r["mask"] == g]) for g in GROUPS
    ])
    np.savez_compressed(
        out_dir / "curves.npz",
        curve_a=curve_a, curve_v=curve_v, groups=np.array(GROUPS),
        seeds=np.array(seeds), t=np.arange(1, p.t_probe + 1),
    )

    _plot_curves(rows, out_dir, p)
    _plot_impact(summaries, out_dir)
    _write_run_notes(out_dir, rows, summaries, p)
    return {"summaries": summaries, "out_dir": out_dir}


def _plot_curves(rows: list[dict], out_dir: Path, p: Params) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    # 每个面板独立纵轴：R1 连续输出的量级远大于其他组，共享纵轴会把 R2–R5 压成一条线
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=False)
    t = np.arange(1, p.t_probe + 1)
    base_curves = np.stack([r["curve_a"][:, 2] for r in rows if r["mask"] == "baseline"])
    base_mean = base_curves.mean(axis=0)
    base_sem = base_curves.std(axis=0, ddof=1) / np.sqrt(len(base_curves))
    for ax, g in zip(axes.flat, GROUPS):
        cur = np.stack([r["curve_a"][:, 2] for r in rows if r["mask"] == g])
        mean = cur.mean(axis=0)
        sem = cur.std(axis=0, ddof=1) / np.sqrt(len(cur))
        if g == "baseline":
            ax.fill_between(t, mean - sem, mean + sem, color="#2e6fd8", alpha=0.18)
            ax.plot(t, mean, color="#2e6fd8", lw=1.4, label="全基线")
        else:
            ax.fill_between(t, mean - sem, mean + sem, color="#2e6fd8", alpha=0.18)
            ax.plot(t, mean, color="#2e6fd8", lw=1.4, label="遮蔽组")
            ax.fill_between(t, base_mean - base_sem, base_mean + base_sem,
                            color="#888888", alpha=0.15)
            ax.plot(t, base_mean, color="#555555", lw=1.0, ls="--", label="全基线")
        ax.set_title(GROUP_LABELS[g] + f"（n={len(cur)}，纵轴独立）", fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("发育遮蔽 v0.1：输出神经元 C 的输出信号 a_C(t)（均值 ± SEM；各面板纵轴独立）", fontsize=13)
    fig.supxlabel("探测步 t（共 120 步；权重与结构冻结）")
    fig.supylabel("输出信号 a_C(t)")
    fig.tight_layout()
    fig.savefig(out_dir / "response_curves.png", dpi=150)
    plt.close(fig)


def _plot_impact(summaries: list[dict], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    all_rs = [s for s in summaries if s["mask"] != "baseline"]

    def bars(ax, rs, k_mean, k_lo, k_hi, color, ylabel, title):
        names = [s["mask"] for s in rs]
        x = np.arange(len(rs))
        y = np.array([s[k_mean] for s in rs], dtype=float)
        lo = np.array([s[k_lo] for s in rs], dtype=float)
        hi = np.array([s[k_hi] for s in rs], dtype=float)
        err_lo = np.maximum(0, y - lo)
        err_hi = np.maximum(0, hi - y)
        ax.bar(x, y, color=color, yerr=[err_lo, err_hi], capsize=4)
        ax.set_xticks(x, names)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        top = float(np.nanmax(y + err_hi)) if len(y) else 0.0
        ax.set_ylim(0, top * 1.25 if top > 0 else 1.0)
        for xi, yi, eh in zip(x, y, err_hi):
            ax.text(xi, yi + eh, f"{yi:.4g}", ha="center", va="bottom", fontsize=8)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    bars(axes[0, 0], all_rs, "curve_diff_a_mean", "curve_diff_a_ci_low",
         "curve_diff_a_ci_high", "#2e6fd8", "影响度_curve（对输出信号）",
         "响应曲线差：全部 R1–R5（全量程）")
    bars(axes[0, 1], all_rs, "activity_diff_rel_mean", "activity_diff_rel_ci_low",
         "activity_diff_rel_ci_high", "#e08b2f", "影响度_count（输出总量相对差）",
         "输出总量相对差：全部 R1–R5（全量程）")
    zoom = [s for s in all_rs if s["mask"] != "R1"]
    bars(axes[1, 0], zoom, "curve_diff_a_mean", "curve_diff_a_ci_low",
         "curve_diff_a_ci_high", "#2e6fd8", "影响度_curve（对输出信号）",
         "响应曲线差：R2–R5 放大（不含 R1）")
    bars(axes[1, 1], zoom, "activity_diff_rel_mean", "activity_diff_rel_ci_low",
         "activity_diff_rel_ci_high", "#e08b2f", "影响度_count（输出总量相对差）",
         "输出总量相对差：R2–R5 放大（不含 R1）")
    fig.suptitle("发育遮蔽 v0.1：单遮蔽影响度（相对全基线，同种子配对；柱=均值，线=95% 自助法 CI）")
    fig.tight_layout()
    fig.savefig(out_dir / "impact.png", dpi=150)
    plt.close(fig)


def _write_run_notes(out_dir: Path, rows: list[dict], summaries: list[dict],
                     p: Params) -> None:
    seeds = sorted({r["seed"] for r in rows})
    crit = baseline_criteria_rates(rows)
    checks = manipulation_checks(rows, p)
    lines = [
        "# 发育遮蔽 v0.1 自动运行记录",
        "",
        f"- 种子：{seeds[0]} .. {seeds[-1]}（共 {len(seeds)} 个）",
        "- 分组：全基线 + 单独遮蔽 R1 / R2 / R3 / R4 / R5（6 组）",
        f"- 发育期 {p.t_dev} 步，探测期 {p.t_probe} 步（冻结）",
        "",
        "## 参数",
        "",
        "```text",
    ]
    for k, v in p.__dict__.items():
        lines.append(f"{k} = {v}")
    lines += ["```", "", "## 汇总表", "",
              "| 组 | 形成率 | 修剪后边数 | 传递成功率 | 输出脉冲数 | 输出信号总量 | 影响度_curve（均值±SD） | 95%CI | 相对活动量差 |",
              "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for s in summaries:
        lines.append(
            f"| {GROUP_LABELS[s['mask']]} | {s['formation_rate_mean']:.3f} | "
            f"{s['edges_after_prune_mean']:.2f} | {s['transmission_success_rate_pooled']:.3f} | "
            f"{_fmt(s['output_spikes_mean'], 2)} | {s['output_signal_total_mean']:.3f} | "
            f"{s['curve_diff_a_mean']:.4f} ± {s['curve_diff_a_sd']:.4f} | "
            f"[{s['curve_diff_a_ci_low']:.4f}, {s['curve_diff_a_ci_high']:.4f}] | "
            f"{_fmt(s['activity_diff_rel_mean'], 4)} |"
        )
    lines += ["", "## 基线五条判据（全基线组通过率）", ""]
    for k, v in crit.items():
        lines.append(f"- {k}: {v:.3f}")
    lines += ["", "## 操控检查", ""]
    for k, v in checks.items():
        if isinstance(v, float):
            lines.append(f"- {k}: {v:.6f}")
        else:
            lines.append(f"- {k}: {v}")
    lines += ["", "## 说明", "",
              "- 影响度_curve = 每个种子先算 (1/T)·Σ|a_C,基线(t) − a_C,遮蔽(t)|，再对种子取均值；主尺子用输出信号 a_C(t)。",
              "- 相对活动量差 = |Σa_C,基线 − Σa_C,遮蔽| / Σa_C,基线（只统计基线输出总量 > 0 的种子）。",
              "- 95%CI 为按种子配对差做 10000 次自助重抽样的百分位区间。",
              "- R1 遮蔽组是连续输出，输出脉冲数不适用，记为 —；其输出总量为连续值。",
              "- 本卡只报效应量与区间，不设“承重/地基”阈值，不下层级结论。",
              ""]
    (out_dir / "run_notes.md").write_text("\n".join(lines), encoding="utf-8")


def print_console(rows: list[dict], summaries: list[dict], params: Params | None = None) -> None:
    p = params or Params()
    print("=" * 112)
    print("发育遮蔽 v0.1 —— 最小单元基线 + 单遮蔽第一轮")
    print("=" * 112)
    print("候选边:", ", ".join(f"{u}→{v}" for u, v in EDGES))
    print("R3 基线布线概率:", " ".join(f"{x:.3f}" for x in wire_probs(masked=False, params=p)))
    print("R3 随机布线概率:", " ".join(f"{x:.3f}" for x in wire_probs(masked=True, params=p)))
    print("-" * 112)
    header = f"{'组':<6}{'形成率':>8}{'修剪后边':>10}{'传递成功':>10}{'输出脉冲':>10}{'输出总量':>10}{'curve差':>12}{'curve差95%CI':>24}{'活动量相对差':>14}"
    print(header)
    for s in summaries:
        ci = f"[{s['curve_diff_a_ci_low']:.4f},{s['curve_diff_a_ci_high']:.4f}]"
        print(f"{s['mask']:<6}{s['formation_rate_mean']:>8.3f}{s['edges_after_prune_mean']:>10.2f}"
              f"{s['transmission_success_rate_pooled']:>10.3f}{_fmt(s['output_spikes_mean'], 2):>10}"
              f"{s['output_signal_total_mean']:>10.3f}{s['curve_diff_a_mean']:>12.4f}{ci:>24}"
              f"{_fmt(s['activity_diff_rel_mean'], 4):>14}")
    print("-" * 112)
    crit = baseline_criteria_rates(rows)
    print("基线五条判据通过率:", "  ".join(f"{k}={v:.3f}" for k, v in crit.items()))
    print("-" * 112)
    for k, v in manipulation_checks(rows, p).items():
        print(f"操控检查  {k}: {v:.6f}" if isinstance(v, float) else f"操控检查  {k}: {v}")
    print("=" * 112)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="发育遮蔽 v0.1 最小仿真")
    ap.add_argument("--out", default="../结果/v0.1", help="输出目录")
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=1000)
    args = ap.parse_args(argv)

    p = Params()
    rows = run_experiment(n_seeds=args.n_seeds, seed_start=args.seed_start, params=p)
    summaries = summary_rows(rows)
    print_console(rows, summaries, p)
    info = save_results(rows, Path(args.out), p)
    print(f"输出已写入: {Path(args.out).resolve()}")
    print("exit=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
