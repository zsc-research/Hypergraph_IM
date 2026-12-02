# -*- coding: utf-8 -*-
"""
消融实验：GA vs GA-Init vs GA-Init-Adaptive vs CSG-GA vs CSG-GA-TargetNode。
- GA：均匀随机初始化 + 固定交叉/变异概率 + 随机变异
- GA-Init：在 GA 基础上使用目标感知混合初始化
- GA-Init-Adaptive：在 GA-Init 基础上使用自适应交叉/变异概率
- CSG-GA：完整算法，进一步使用目标邻居感知变异；交叉去重后长度不足时，从未入选的全图节点均匀不放回补足
- CSG-GA-TargetNode：在 CSG-GA 基础上，交叉修复的空位改为从未入选的目标节点均匀不放回补足

算法与评估逻辑与论文主实验脚本 HyperGraph_IM_ImprovedGA.py 一致（不依赖 main.py）。
各算法独立重复 ABLATION_REPEATS 次，指标取均值；演化轨迹仅绘制各代历史最优适应度
best_fitness（按次运行按代平均），五种 GA 合并在一张收敛对比图中。
"""

from __future__ import annotations

import os
from experiment_support import (ExperimentRunError, require_successful_runs, make_run_directory,
                                node_mapping_payload, percentage_seed_budget)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import csv
import datetime
import hashlib
import importlib.util
import json
import math
import platform
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, FormatStrFormatter
import numpy as np


def _configure_matplotlib_chinese_font() -> None:
    """与 main.py 一致，使标题/图例中的中文可显示，避免方框乱码。"""
    try:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [
            "Arial",
            "Helvetica",
            "Microsoft YaHei",
            "SimHei",
            "SimSun",
            "Noto Sans CJK SC",
            "DejaVu Sans",
        ]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass


_configure_matplotlib_chinese_font()


# ===================== Publication-style plotting presets =====================
# Nature Portfolio / Elsevier-IPM style figures are usually read at single- or
# double-column width. Keep all sizes in inches because Matplotlib uses inches.
MM_TO_INCH = 1.0 / 25.4
SINGLE_COLUMN_WIDTH = 89.0 * MM_TO_INCH
DOUBLE_COLUMN_WIDTH = 183.0 * MM_TO_INCH
PUBLICATION_DPI = 1200

NATURE_COLORS = {
    "GA": "#8A8F98",                   # neutral gray baseline
    "GA-Init": "#4E79A7",              # muted steel blue
    "GA-Init-Adaptive": "#59A14F",     # muted green
    "CSG-GA": "#D55E00",          # vermilion accent, consistent with main.py
    "CSG-GA-TargetNode": "#CC79A7",  # purple, distinct from CSG-GA
}
NATURE_BAR_COLORS = {
    "GA": "#C4C9D1",
    "GA-Init": "#6F9DC6",
    "GA-Init-Adaptive": "#7FBF78",
    "CSG-GA": "#D55E00",
    "CSG-GA-TargetNode": "#D7A6C4",
}
NATURE_MARKERS = {
    "GA": "o",
    "GA-Init": "s",
    "GA-Init-Adaptive": "D",
    "CSG-GA": "^",
    "CSG-GA-TargetNode": "v",
}
NATURE_LINESTYLES = {
    "GA": "-",
    "GA-Init": "--",
    "GA-Init-Adaptive": ":",
    "CSG-GA": "-.",
    "CSG-GA-TargetNode": (0, (3, 1, 1, 1)),
}
NATURE_HATCHES = {
    "GA": "",
    "GA-Init": "",
    "GA-Init-Adaptive": "",
    "CSG-GA": "",
    "CSG-GA-TargetNode": "",
}


def _configure_publication_matplotlib() -> None:
    """Apply a compact, publication-oriented Matplotlib theme."""
    _configure_matplotlib_chinese_font()
    plt.style.use("default")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "Microsoft YaHei",
                "SimHei",
                "DejaVu Sans",
            ],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "axes.titlepad": 2,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#222222",
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "lines.linewidth": 1.35,
            "figure.dpi": 180,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.unicode_minus": False,
            "savefig.dpi": PUBLICATION_DPI,
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _style_publication_axis(
    ax: Any,
    *,
    grid_axis: str = "y",
    show_minor_y: bool = True,
) -> None:
    """Use light axes and a subtle reading grid suitable for printed figures."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#222222")
        ax.spines[side].set_linewidth(0.65)
    ax.tick_params(axis="both", which="both", colors="#222222", direction="out")
    ax.grid(
        True,
        which="major",
        axis=grid_axis,
        color="#d9d9d9",
        linestyle="-",
        linewidth=0.45,
        alpha=0.75,
        zorder=0,
    )
    if show_minor_y:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(
            True,
            which="minor",
            axis="y",
            color="#eeeeee",
            linestyle="-",
            linewidth=0.35,
            alpha=0.7,
            zorder=0,
        )
    ax.set_axisbelow(True)


def _save_publication_figure(fig: Any, save_path: Optional[str]) -> None:
    """Save high-resolution PNG and a vector PDF companion for manuscripts."""
    if not save_path:
        return
    fig.savefig(
        save_path,
        dpi=PUBLICATION_DPI,
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor="white",
    )
    root, _ = os.path.splitext(save_path)
    fig.savefig(
        f"{root}.pdf",
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor="white",
    )

# ===================== 从主实验脚本复用（与论文主实验一致） =====================
_HG_IM_SCRIPT = "HyperGraph_IM_ImprovedGA.py"
_HG_IM_MODULE_KEY = "hypergraph_im_improved_ga"


def _ablation_script_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _load_primary_experiment_module():
    """加载 HyperGraph_IM_ImprovedGA.py（文件名含大写，使用 importlib）。"""
    if _HG_IM_MODULE_KEY in sys.modules:
        return sys.modules[_HG_IM_MODULE_KEY]
    module_path = os.path.join(_ablation_script_dir(), _HG_IM_SCRIPT)
    if not os.path.isfile(module_path):
        raise ImportError(f"未找到主实验脚本: {module_path}")
    spec = importlib.util.spec_from_file_location(_HG_IM_MODULE_KEY, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载主实验模块: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_HG_IM_MODULE_KEY] = module
    spec.loader.exec_module(module)
    return module


_hg_im = _load_primary_experiment_module()

Hypergraph = _hg_im.Hypergraph
_chart_title = _hg_im._chart_title
_list_data_files_in_project = _hg_im._list_data_files_in_project
_project_data_dir = _hg_im._project_data_dir
_resolve_user_data_path = _hg_im._resolve_user_data_path
compute_fitness = _hg_im.compute_fitness
define_target_simple = _hg_im.define_target_simple
define_target_top_hyperdegree = _hg_im.define_target_top_hyperdegree
evaluate_influence = _hg_im.evaluate_influence
fitness_function = _hg_im.fitness_function
initialize_population = _hg_im.initialize_population
load_hypergraph_from_file = _hg_im.load_hypergraph_from_file
tournament_selection = _hg_im.tournament_selection
adaptive_probabilities = _hg_im.adaptive_probabilities
compute_population_convergence = _hg_im.compute_population_convergence
PRIMARY_EXPERIMENT_SCRIPT = _HG_IM_SCRIPT

# 与主实验脚本中消融/对比实验一致的重复次数与种子基
ABLATION_REPEATS = 30
ABLATION_MAX_GENERATIONS = 200
ABLATION_BASE_SEED = 42
ABLATION_POP_SIZE = 128
ABLATION_CROSSOVER_PROB = 0.9
ABLATION_MUTATION_PROB = 0.1
ABLATION_TOURNAMENT_SIZE = 3
ABLATION_TR1 = 0.5
ABLATION_TR2 = 0.5


# ===================== 并行执行配置（标准库） =====================
_PARALLEL_CONFIG_LOGGED = False


def _get_total_memory_gb() -> Optional[float]:
    """使用标准库获取物理内存；获取失败时返回 None。"""
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.ullTotalPhys / (1024 ** 3)
        except Exception:
            return None
    else:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return (pages * page_size) / (1024 ** 3)
        except (AttributeError, OSError, ValueError):
            return None
    return None


def _max_parallel_workers(task_count: int) -> int:
    """Respect the same explicit process limit as the primary experiments."""
    raw_limit = os.environ.get("HG_IM_MAX_WORKERS", "30")
    try:
        configured_limit = int(raw_limit)
    except ValueError as exc:
        raise ValueError("HG_IM_MAX_WORKERS must be a positive integer") from exc
    if configured_limit < 1:
        raise ValueError("HG_IM_MAX_WORKERS must be a positive integer")
    configured_limit = min(30, configured_limit)
    if task_count > 0:
        configured_limit = min(configured_limit, task_count)
    return configured_limit


def _run_parallel_tasks(task_func, task_args: List[Tuple], task_label: str) -> List[Dict[str, Any]]:
    """统一进程池调度入口；单个任务失败不会影响其他任务。"""
    global _PARALLEL_CONFIG_LOGGED

    if not task_args:
        return []

    max_workers = _max_parallel_workers(len(task_args))
    if not _PARALLEL_CONFIG_LOGGED:
        mem = _get_total_memory_gb()
        mem_text = f"{mem:.1f}GB" if mem is not None else "未知"
        print(f"并行执行配置: CPU逻辑线程={os.cpu_count() or 1}, 物理内存={mem_text}, 最大进程数={max_workers}")
        _PARALLEL_CONFIG_LOGGED = True

    if max_workers <= 1 or len(task_args) == 1:
        return [task_func(args) for args in task_args]

    results: List[Optional[Dict[str, Any]]] = [None] * len(task_args)
    try:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_pos = {
                executor.submit(task_func, args): pos
                for pos, args in enumerate(task_args)
            }
            for future in as_completed(future_to_pos):
                pos = future_to_pos[future]
                try:
                    results[pos] = future.result()
                except Exception as exc:
                    print(f"    警告: 并行任务 {task_label}#{pos + 1} 崩溃: {exc}")
                    fail: Dict[str, Any] = {"ok": False, "index": pos, "error": str(exc)}
                    if pos < len(task_args) and len(task_args[pos]) >= 2:
                        fail["index"] = task_args[pos][0]
                        fail["algorithm"] = task_args[pos][1]
                    results[pos] = fail
    except Exception as exc:
        print(f"    警告: 进程池启动失败，{task_label} 将退回串行执行: {exc}")
        return [task_func(args) for args in task_args]

    return [res for res in results if res is not None]


def _run_ablation_ga_worker(args: Tuple) -> Dict[str, Any]:
    """五种 GA 变体的单次消融任务。"""
    index, algorithm_key, hypergraph, target_nodes, budget, seed = args[:6]
    options = dict(args[6]) if len(args) > 6 else _ablation_ga_options()
    try:
        random.seed(seed)
        np.random.seed(seed)
        t0 = time.time()

        if algorithm_key == "GA":
            seeds, history = original_genetic_algorithm(
                hypergraph, target_nodes, budget, verbose=False, **options
            )
            final_fitness = float(history["final_fitness"])
        elif algorithm_key == "GA-Init":
            seeds, history = init_genetic_algorithm(
                hypergraph, target_nodes, budget, verbose=False, **options
            )
            final_fitness = float(history["final_fitness"])
        elif algorithm_key == "GA-Init-Adaptive":
            seeds, history = init_adaptive_genetic_algorithm(
                hypergraph, target_nodes, budget, verbose=False, **options
            )
            final_fitness = float(history["final_fitness"])
        elif algorithm_key == "CSG-GA":
            seeds, history = improved_genetic_algorithm(
                hypergraph,
                target_nodes,
                budget,
                verbose=False,
                **options,
            )
            final_fitness = float(history["final_fitness"])
        elif algorithm_key == "CSG-GA-TargetNode":
            seeds, history = improved_genetic_algorithm_targetnode_fill(
                hypergraph,
                target_nodes,
                budget,
                verbose=False,
                **options,
            )
            final_fitness = float(history["final_fitness"])
        else:
            raise ValueError(f"未知 GA 算法: {algorithm_key}")

        return {
            "ok": True,
            "index": index,
            "algorithm": algorithm_key,
            "seeds": seeds,
            "history": history,
            "final_fitness": final_fitness,
            "time": time.time() - t0,
        }
    except Exception as exc:
        import traceback

        return {
            "ok": False,
            "index": index,
            "algorithm": algorithm_key,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def _generation_axis_ticks(n_gen: int) -> np.ndarray:
    """演化轨迹横轴刻度（与 main.py 一致：200 代时步长 50）。"""
    if n_gen <= 1:
        return np.array([1], dtype=float)
    step = 50 if n_gen > 100 else max(1, int(round(n_gen / 5.0)))
    ticks = list(range(0, n_gen + 1, step))
    if ticks[-1] != n_gen:
        ticks.append(n_gen)
    return np.asarray(ticks, dtype=float)


def _evolution_trajectory_yaxis_decimals(yticks: np.ndarray) -> int:
    """演化轨迹图纵轴小数位：默认2位；刻度四舍五入到2位后若重复则用3位。"""
    labels_2 = [f"{float(v):.2f}" for v in yticks]
    return 3 if len(labels_2) != len(set(labels_2)) else 2


def plot_ablation_convergence_combined(
    avg_histories: Dict[str, Dict[str, Any]],
    *,
    hypergraph_stem: str = "dataset",
    save_path: Optional[str] = None,
) -> None:
    """
    五条 best_fitness 收敛曲线（各算法多次独立运行后对每代取算术平均）。
    标题 / 轴 / 图例为英文，标题格式与 main.py 一致：[stem] – description。
    """
    _configure_publication_matplotlib()
    series = [
        ("GA", "GA", NATURE_COLORS["GA"], NATURE_LINESTYLES["GA"]),
        ("GA-Init", "GA-Init", NATURE_COLORS["GA-Init"], NATURE_LINESTYLES["GA-Init"]),
        (
            "GA-Init-Adaptive",
            "GA-Init-Adaptive",
            NATURE_COLORS["GA-Init-Adaptive"],
            NATURE_LINESTYLES["GA-Init-Adaptive"],
        ),
        ("CSG-GA", "CSG-GA", NATURE_COLORS["CSG-GA"], NATURE_LINESTYLES["CSG-GA"]),
        (
            "CSG-GA-TargetNode",
            "CSG-GA-TargetNode",
            NATURE_COLORS["CSG-GA-TargetNode"],
            NATURE_LINESTYLES["CSG-GA-TargetNode"],
        ),
    ]
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.65))
    plotted = False
    for key, label, color, linestyle in series:
        hist = avg_histories.get(key) or {}
        bf = hist.get("best_fitness") or []
        if not bf:
            print(f"警告: {key} 无 best_fitness 历史，跳过该曲线")
            continue
        generations = range(1, len(bf) + 1)
        ax.plot(
            generations,
            bf,
            color=color,
            linestyle=linestyle,
            linewidth=1.35,
            marker=NATURE_MARKERS.get(key, "o"),
            markersize=3.3,
            markevery=max(1, len(bf) // 8),
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.45,
            label=label,
        )
        plotted = True
    if not plotted:
        print("警告: 没有可绘制的历史数据")
        plt.close(fig)
        return

    ax.set_xlabel("Generation")
    ax.set_ylabel("Mean best fitness")
    ax.set_title(
        _chart_title(hypergraph_stem, "Ablation convergence"),
    )
    ax.legend(loc="best", handlelength=2.0)
    n_gen = 0
    for key, _, _, _ in series:
        bf_len = len((avg_histories.get(key) or {}).get("best_fitness") or [])
        n_gen = max(n_gen, bf_len)
    if n_gen > 0:
        ax.set_xlim(0.0, float(n_gen))
        ax.set_xticks(_generation_axis_ticks(n_gen))
    _style_publication_axis(ax, grid_axis="both", show_minor_y=False)
    yticks = ax.get_yticks()
    ax.yaxis.set_major_formatter(
        FormatStrFormatter(f"%.{_evolution_trajectory_yaxis_decimals(yticks)}f")
    )
    fig.tight_layout(pad=0.3)
    _save_publication_figure(fig, save_path)
    plt.show()
    plt.close(fig)


def plot_ablation_algorithm_bars(
    results: Dict[str, Dict],
    *,
    hypergraph_stem: str = "dataset",
    save_path: Optional[str] = None,
) -> None:
    """
    消融柱状图：白底、四周边框、极淡主次网格（横纵），横轴标签略减小倾斜；
    与 main.py 柱状图标题格式一致，但不使用 seaborn 灰底样式。
    """
    if not results:
        print("警告: 没有结果数据可绘制")
        return

    _configure_publication_matplotlib()

    algorithms = list(results.keys())
    n = len(algorithms)
    x = np.arange(n, dtype=float)
    bar_width = 0.56

    fitness_values = [results[algo]["fitness"] for algo in algorithms]
    coverage_values = [results[algo]["target_coverage"] for algo in algorithms]
    suppression_values = [results[algo]["nontarget_suppression"] for algo in algorithms]

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN_WIDTH, 2.75))
    fig.suptitle(
        _chart_title(hypergraph_stem, "Ablation performance comparison"),
        fontsize=7,
        y=0.955,
    )
    colors = [NATURE_BAR_COLORS.get(algo, "#8F8F8F") for algo in algorithms]
    hatches = [NATURE_HATCHES.get(algo, "") for algo in algorithms]

    def _draw_bars_panel(
        ax: Any,
        values: List[float],
        *,
        title: str,
        ylabel: str,
    ) -> None:
        vals = [float(v) for v in values]
        bars = ax.bar(
            x,
            vals,
            width=bar_width,
            color=colors,
            alpha=1.0,
            align="center",
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
        for bar, hatch, algo in zip(bars, hatches, algorithms):
            bar.set_hatch(hatch)
            if algo == "CSG-GA":
                bar.set_edgecolor("#7A3200")
                bar.set_linewidth(0.65)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(
            algorithms,
            rotation=32,
            ha="right",
            fontsize=6.0,
        )
        ax.tick_params(axis="x", pad=1.5)
        ax.set_xlim(x.min() - 0.48, x.max() + 0.48)

        if not all(np.isfinite(v) for v in vals):
            raise ValueError("cannot plot non-finite experiment metrics")
        lo = min(vals) if vals else 0.0
        hi = max(vals) if vals else 0.0
        span = max(hi, 0.0) - min(lo, 0.0) or 1.0
        ymin = min(lo, 0.0) - (span * 0.12 if lo < 0 else 0.0)
        ymax = max(hi, 0.0) + span * 0.16
        ax.set_ylim(ymin, ymax)
        yspan = ymax - ymin
        off = max(yspan * 0.016, hi * 0.018 if hi > 0 else 0.01)

        for bar, val in zip(bars, vals):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + off if val >= 0 else h - off,
                f"{val:.3f}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=6,
                clip_on=False,
            )

        top_txt = hi + off
        if top_txt > ymax * 0.999:
            ax.set_ylim(ymin, max(ymax, top_txt * 1.05))

        ax.set_yticks(np.linspace(ymin, ax.get_ylim()[1], 6))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        _style_publication_axis(ax, grid_axis="y", show_minor_y=False)

    _draw_bars_panel(
        axes[0],
        fitness_values,
        title="Fitness",
        ylabel="Fitness",
    )
    _draw_bars_panel(
        axes[1],
        coverage_values,
        title="Target coverage",
        ylabel="Coverage",
    )
    _draw_bars_panel(
        axes[2],
        suppression_values,
        title="Non-target suppression",
        ylabel="Suppression rate",
    )

    fig.tight_layout(
        rect=[0.02, 0.02, 0.98, 0.94],
        pad=0.25,
        w_pad=0.65,
        h_pad=0.35,
    )
    _save_publication_figure(fig, save_path)
    plt.show()
    plt.close(fig)


def _average_convergence_histories(
    histories: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """对多次运行的 best_fitness 按代取算术平均（演化轨迹图仅使用此项）。"""
    return {"best_fitness": _average_history_field(histories, "best_fitness")}


def _average_history_field(histories: List[Dict[str, Any]], field: str) -> List[float]:
    """对多次运行的指定 history 序列按代取算术平均。"""
    valid = [h for h in histories if h.get(field)]
    if not valid:
        return []
    n_gen = len(valid[0][field])
    if not all(len(h.get(field, [])) == n_gen for h in valid):
        valid = [valid[0]]
    return np.mean([h[field] for h in valid], axis=0).tolist()


# ---------------------------------------------------------------------------
# 原始 GA：初始化（全图均匀随机）
# ---------------------------------------------------------------------------
def initialize_population_uniform(hypergraph: Hypergraph, budget: int,
                                  pop_size: int) -> List[List]:
    """Uniform initialization using the same validity rules as the main GA."""
    _hg_im._validate_seed_budget(hypergraph, budget)
    pop_size = _hg_im._validate_ga_integer(pop_size, "pop_size")
    return [_hg_im.initialize_individual(hypergraph, set(), budget) for _ in range(pop_size)]


# ---------------------------------------------------------------------------
# 修复：去重并补齐 / 截断至长度 budget
# ---------------------------------------------------------------------------
def repair_individual(individual: List, hypergraph: Hypergraph,
                      target_nodes: Set, budget: int) -> List:
    """All variants share the main GA's repair policy."""
    return _hg_im._repair_seed_individual(individual, hypergraph, target_nodes, budget)


# ---------------------------------------------------------------------------
# 交叉：两点交叉 + 修复
# ---------------------------------------------------------------------------
def simple_crossover(parent1: List, parent2: List, hypergraph: Hypergraph,
                     target_nodes: Set) -> Tuple[List, List]:
    """All variants share the same crossover and duplicate repair."""
    return _hg_im.crossover(parent1, parent2, hypergraph, target_nodes)


# ---------------------------------------------------------------------------
# 变异：随机选一个位置，替换为候选池中的随机节点
# ---------------------------------------------------------------------------
def simple_mutation(individual: List, hypergraph: Hypergraph,
                    target_nodes: Set) -> List:
    """Uniform replacement used in the three mutation-ablation variants."""
    return _hg_im.uniform_mutation(individual, hypergraph, target_nodes)


# ---------------------------------------------------------------------------
# 原始 GA 主过程
# ---------------------------------------------------------------------------
def _ablation_ga_options(**overrides) -> Dict[str, Any]:
    """Resolve configuration once and pass it explicitly across spawn workers."""
    options = {
        "max_generations": ABLATION_MAX_GENERATIONS,
        "pop_size": ABLATION_POP_SIZE,
        "crossover_prob": ABLATION_CROSSOVER_PROB,
        "mutation_prob": ABLATION_MUTATION_PROB,
        "tournament_size": ABLATION_TOURNAMENT_SIZE,
    }
    options.update({key: value for key, value in overrides.items() if value is not None})
    return options


def original_genetic_algorithm(hypergraph: Hypergraph, target_nodes: Set, budget: int,
                     max_generations: Optional[int] = None,
                     pop_size: Optional[int] = None, crossover_prob: Optional[float] = None,
                     mutation_prob: Optional[float] = None, tournament_size: Optional[int] = None,
                     verbose: bool = True) -> Tuple[List, Dict[str, Any]]:
    """Controlled ablation with fixed rates, uniform mutation, and shared elitism."""
    return _hg_im.run_genetic_algorithm(
        hypergraph, target_nodes, budget, verbose=verbose, initializer="uniform",
        adaptive=False, mutation="uniform", **_ablation_ga_options(
            max_generations=max_generations, pop_size=pop_size,
            crossover_prob=crossover_prob, mutation_prob=mutation_prob,
            tournament_size=tournament_size))


def init_genetic_algorithm(hypergraph: Hypergraph, target_nodes: Set, budget: int,
                     max_generations: Optional[int] = None,
                     pop_size: Optional[int] = None, crossover_prob: Optional[float] = None,
                     mutation_prob: Optional[float] = None, tournament_size: Optional[int] = None,
                     verbose: bool = True) -> Tuple[List, Dict[str, Any]]:
    """Controlled ablation with fixed rates, uniform mutation, and shared elitism."""
    return _hg_im.run_genetic_algorithm(
        hypergraph, target_nodes, budget, verbose=verbose, initializer="mixed",
        adaptive=False, mutation="uniform", **_ablation_ga_options(
            max_generations=max_generations, pop_size=pop_size,
            crossover_prob=crossover_prob, mutation_prob=mutation_prob,
            tournament_size=tournament_size))


def init_adaptive_genetic_algorithm(hypergraph: Hypergraph, target_nodes: Set, budget: int,
                                    max_generations: Optional[int] = None,
                                    pop_size: Optional[int] = None, tournament_size: Optional[int] = None,
                                    verbose: bool = True, crossover_prob: Optional[float] = None,
                                    mutation_prob: Optional[float] = None) -> Tuple[List, Dict[str, Any]]:
    """Mixed initialization and adaptive rates; only mutation differs from full GA."""
    return _hg_im.run_genetic_algorithm(
        hypergraph, target_nodes, budget, verbose=verbose, initializer="mixed", adaptive=True,
        mutation="uniform", **_ablation_ga_options(
            max_generations=max_generations, pop_size=pop_size,
            crossover_prob=crossover_prob, mutation_prob=mutation_prob,
            tournament_size=tournament_size))


def improved_genetic_algorithm(hypergraph: Hypergraph, target_nodes: Set, budget: int,
                               max_generations: Optional[int] = None,
                               pop_size: Optional[int] = None, verbose: bool = True,
                               crossover_prob: Optional[float] = None,
                               mutation_prob: Optional[float] = None,
                               tournament_size: Optional[int] = None) -> Tuple[List, Dict[str, Any]]:
    """Full CSG-GA with the same explicit configuration as the other variants."""
    return _hg_im.run_genetic_algorithm(
        hypergraph, target_nodes, budget, verbose=verbose, initializer="mixed", adaptive=True,
        mutation="intelligent", **_ablation_ga_options(
            max_generations=max_generations, pop_size=pop_size,
            crossover_prob=crossover_prob, mutation_prob=mutation_prob,
            tournament_size=tournament_size))


def _repair_seed_individual_targetnode(individual: List, hypergraph: Hypergraph,
                                    target_nodes: Set, budget: int) -> List:
    """Variant repair: keep the first hypergraph node, then fill from unused targets.

    Scan left to right and keep the first hypergraph node. When the chromosome
    is short, sample an unused target node uniformly without replacement
    and append it.
    """
    k = _hg_im._validate_seed_budget(hypergraph, budget, allow_zero=True)
    unique = []
    seen = set()
    for node_id in individual:
        if node_id in hypergraph.nodes and node_id not in seen:
            unique.append(node_id)
            seen.add(node_id)
    if len(unique) > k:
        return random.sample(unique, k)
    needed = k - len(unique)
    if needed:
        candidates = sorted((set(target_nodes) & set(hypergraph.nodes)) - seen)
        unique.extend(random.sample(candidates, needed))
    return unique


def _crossover_targetnode_fill(parent1: List, parent2: List, hypergraph: Hypergraph,
                            target_nodes: Set, use_uniform: bool = False) -> Tuple[List, List]:
    """Main two-point crossover, filling vacancies from unused target nodes."""
    k = _hg_im._validate_seed_budget(hypergraph, len(parent1), allow_zero=True)
    p1 = _repair_seed_individual_targetnode(parent1, hypergraph, target_nodes, k)
    p2 = _repair_seed_individual_targetnode(parent2, hypergraph, target_nodes, k)
    if k == 0:
        return [], []
    child1, child2 = p1.copy(), p2.copy()
    if use_uniform:
        for i in range(k):
            if random.random() < 0.5:
                child1[i], child2[i] = p2[i], p1[i]
    else:
        pos1, pos2 = sorted(random.sample(range(k + 1), 2))
        child1[pos1:pos2], child2[pos1:pos2] = p2[pos1:pos2], p1[pos1:pos2]
    repaired_budget = len(p1)
    return (
        _repair_seed_individual_targetnode(child1, hypergraph, target_nodes, repaired_budget),
        _repair_seed_individual_targetnode(child2, hypergraph, target_nodes, repaired_budget),
    )


def improved_genetic_algorithm_targetnode_fill(hypergraph: Hypergraph, target_nodes: Set,
                                            budget: int, max_generations: int = None,
                                            pop_size: int = None,
                                            verbose: bool = True,
                                            crossover_prob: Optional[float] = None,
                                            mutation_prob: Optional[float] = None,
                                            tournament_size: Optional[int] = None) -> Tuple[List, Dict[str, Any]]:
    """CSG-GA-TargetNode: same operators as CSG-GA, but crossover repair fills from unused target nodes."""
    if budget > len(target_nodes):
        raise ValueError("CSG-GA-TargetNode requires budget <= target count for target-only repair")
    original_crossover = _hg_im.crossover
    _hg_im.crossover = _crossover_targetnode_fill
    try:
        return improved_genetic_algorithm(
            hypergraph,
            target_nodes,
            budget,
            max_generations=max_generations,
            pop_size=pop_size,
            verbose=verbose,
            crossover_prob=crossover_prob,
            mutation_prob=mutation_prob,
            tournament_size=tournament_size,
        )
    finally:
        _hg_im.crossover = original_crossover


def _build_comparison_record(
    hypergraph: Hypergraph,
    target_nodes: Set,
    seeds: List,
    fitness: float,
    elapsed: float,
) -> Dict[str, Any]:
    """构造与 main 中 plot_algorithm_comparison 兼容的结果字典。"""
    ft, fn = evaluate_influence(hypergraph, seeds, target_nodes)
    if target_nodes and len(hypergraph.nodes) > len(target_nodes):
        suppression = 1.0 - fn / (len(hypergraph.nodes) - len(target_nodes))
    else:
        suppression = 0.0
    return {
        "seeds": seeds,
        "fitness": fitness,
        "target_coverage": ft / len(target_nodes) if target_nodes else 0.0,
        "nontarget_suppression": suppression,
        "time": elapsed,
        "target_influence": ft,
        "nontarget_influence": fn,
    }


def _aggregate_runs_to_result(hypergraph, target_nodes, runs, budget=None):
    """Validate the ablation repeat group before computing any mean or best run."""
    runs = require_successful_runs(runs, ABLATION_REPEATS, "Ablation",
                                  numeric_fields=("final_fitness", "time"),
                                  expected_budget=budget, allowed_nodes=hypergraph.nodes)
    recs = [_build_comparison_record(hypergraph, target_nodes, r["seeds"],
                                    float(r["final_fitness"]), float(r["time"])) for r in runs]
    fitnesses = [r["fitness"] for r in recs]
    result = {key: float(np.mean([rec[key] for rec in recs])) for key in
              ("fitness", "target_coverage", "nontarget_suppression", "time", "target_influence", "nontarget_influence")}
    result.update(seeds=list(runs[int(np.argmax(fitnesses))]["seeds"]),
                  std_fitness=float(np.std(fitnesses)), num_repeats=len(runs), num_success=len(runs), num_failed=0)
    return result


# ============================== 实验结果持久化 ==============================


def _ablation_exp_dir(hypergraph_stem: str) -> str:
    return make_run_directory(hypergraph_stem, "Ablation")


def _to_original_ids(hypergraph: Hypergraph, node_ids: List) -> List:
    if hypergraph.use_mapping:
        return [hypergraph.get_original_id(nid) for nid in node_ids]
    return list(node_ids)


def _hypergraph_stats_dict(hypergraph: Hypergraph) -> Dict[str, Any]:
    degrees = [node.Degree for node in hypergraph.nodes.values()]
    edge_sizes = [edge.Hdegree for edge in hypergraph.edges.values()]
    return {
        "num_nodes": hypergraph.node_count,
        "num_hyperedges": hypergraph.edge_count,
        "use_mapping": hypergraph.use_mapping,
        "avg_node_degree": float(np.mean(degrees)) if degrees else 0.0,
        "max_node_degree": int(max(degrees)) if degrees else 0,
        "avg_hyperedge_size": float(np.mean(edge_sizes)) if edge_sizes else 0.0,
    }


def _file_sha256(path: str) -> Optional[str]:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _write_json(path: str, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _write_csv(path: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_seed_file(
    path: str,
    *,
    algorithm: str,
    budget_k: int,
    seed_ids: List,
    seed_selection: str,
    num_repeats: int,
    fitness_mean: float,
    fitness_std: float,
    best_run_index: int,
    best_run_fitness: float,
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# algorithm={algorithm}\n")
        f.write(f"# budget_k={budget_k}\n")
        f.write(f"# num_seeds={len(seed_ids)}\n")
        f.write(f"# seed_selection={seed_selection}\n")
        f.write(f"# num_repeats={num_repeats}\n")
        f.write(f"# fitness_mean={fitness_mean:.6f}\n")
        f.write(f"# fitness_std={fitness_std:.6f}\n")
        f.write(f"# best_run_index={best_run_index}\n")
        f.write(f"# best_run_fitness={best_run_fitness:.6f}\n\n")
        for sid in seed_ids:
            f.write(f"{sid}\n")


def _write_per_run_seed_file(
    path: str,
    *,
    algorithm: str,
    budget_k: int,
    run_index: int,
    common_seed: int,
    seed_ids: List,
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# algorithm={algorithm}\n")
        f.write(f"# budget_k={budget_k}\n")
        f.write(f"# run_index={run_index}\n")
        f.write(f"# common_seed={common_seed}\n")
        f.write(f"# num_seeds={len(seed_ids)}\n\n")
        for sid in seed_ids:
            f.write(f"{sid}\n")


ABLATION_REPEAT_RUN_CSV_FIELDS = [
    "run_index",
    "common_seed",
    "effective_budget_k",
    "final_fitness",
    "target_coverage",
    "nontarget_suppression",
    "target_influence",
    "nontarget_influence",
    "total_spread",
    "non_target_ratio",
    "runtime_sec",
    "ok",
    "error",
    "seed_node_ids",
]

ABLATION_ALL_RUNS_CSV_FIELDS = [
    "algorithm",
    "run_index",
    "common_seed",
    "effective_budget_k",
    "final_fitness",
    "target_coverage",
    "nontarget_suppression",
    "target_influence",
    "nontarget_influence",
    "total_spread",
    "non_target_ratio",
    "runtime_sec",
    "ok",
    "error",
    "seed_node_ids",
]


def _common_seed_for_run(budget_effective: int, run_index: int) -> int:
    return ABLATION_BASE_SEED + budget_effective * 100 + run_index


def _ablation_run_detail_rows(
    hypergraph: Hypergraph,
    target_nodes: Set,
    runs: List[Dict[str, Any]],
    *,
    algorithm: Optional[str] = None,
    budget_effective: Optional[int] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    nontarget_count = len(hypergraph.nodes) - len(target_nodes)
    for run in runs:
        ok = bool(run.get("ok", False))
        seeds = run.get("seeds", [])
        fitness = float(run.get("final_fitness", 0.0))
        elapsed = float(run.get("time", 0.0))
        if ok and seeds:
            rec = _build_comparison_record(hypergraph, target_nodes, seeds, fitness, elapsed)
            target_coverage = rec["target_coverage"]
            nontarget_suppression = rec["nontarget_suppression"]
            target_influence = rec["target_influence"]
            nontarget_influence = rec["nontarget_influence"]
        else:
            target_coverage = 0.0
            nontarget_suppression = 0.0
            target_influence = 0
            nontarget_influence = 0
        total_spread = (
            (target_influence + nontarget_influence) / hypergraph.node_count
            if hypergraph.node_count
            else 0.0
        )
        non_target_ratio = (
            nontarget_influence / nontarget_count if nontarget_count > 0 else 0.0
        )
        seed_ids_json = json.dumps(
            _to_original_ids(hypergraph, list(seeds)) if seeds else [],
            ensure_ascii=False,
        )
        row: Dict[str, Any] = {
            "run_index": int(run.get("run_index", 0)),
            "common_seed": int(run.get("common_seed", 0)),
            "effective_budget_k": int(
                budget_effective if budget_effective is not None else run.get("effective_budget_k", 0)
            ),
            "final_fitness": fitness,
            "target_coverage": target_coverage,
            "nontarget_suppression": nontarget_suppression,
            "target_influence": target_influence,
            "nontarget_influence": nontarget_influence,
            "total_spread": total_spread,
            "non_target_ratio": non_target_ratio,
            "runtime_sec": elapsed,
            "ok": ok,
            "error": str(run.get("error", "") or ""),
            "seed_node_ids": seed_ids_json,
        }
        if algorithm is not None:
            row["algorithm"] = algorithm
        rows.append(row)
    return rows


def _save_ablation_per_run_seed_files(
    seeds_algo_dir: str,
    *,
    hypergraph: Hypergraph,
    algorithm: str,
    budget_k: int,
    runs: List[Dict[str, Any]],
) -> None:
    os.makedirs(seeds_algo_dir, exist_ok=True)
    for run_i, run in enumerate(runs):
        run_index = int(run.get("run_index", run_i))
        common_seed = int(run.get("common_seed", 0))
        seeds = run.get("seeds", [])
        orig_ids = _to_original_ids(hypergraph, list(seeds)) if seeds else []
        _write_per_run_seed_file(
            os.path.join(seeds_algo_dir, f"run_{run_index:02d}.txt"),
            algorithm=algorithm,
            budget_k=budget_k,
            run_index=run_index,
            common_seed=common_seed,
            seed_ids=orig_ids,
        )


def _best_run_index(runs: List[Dict[str, Any]]) -> int:
    if not runs:
        return 0
    return int(np.argmax([float(r.get("final_fitness", 0.0)) for r in runs]))


def _ablation_summary_row(
    algorithm: str,
    res: Dict[str, Any],
    runs: List[Dict[str, Any]],
    *,
    hypergraph: Hypergraph,
    target_nodes: Set,
    budget_effective: int,
) -> Dict[str, Any]:
    times = [float(r.get("time", 0.0)) for r in runs]
    best_idx = _best_run_index(runs)
    best_fitness = float(runs[best_idx].get("final_fitness", 0.0)) if runs else 0.0
    detail_rows = _ablation_run_detail_rows(
        hypergraph,
        target_nodes,
        runs,
        algorithm=algorithm,
        budget_effective=budget_effective,
    )
    cov_vals = [float(r.get("target_coverage", 0.0)) for r in detail_rows]
    sup_vals = [float(r.get("nontarget_suppression", 0.0)) for r in detail_rows]
    ntr_vals = [float(r.get("non_target_ratio", 0.0)) for r in detail_rows]
    spr_vals = [float(r.get("total_spread", 0.0)) for r in detail_rows]
    return {
        "algorithm": algorithm,
        "fitness_mean": float(res.get("fitness", 0.0)),
        "fitness_std": float(res.get("std_fitness", 0.0)),
        "target_coverage_mean": float(res.get("target_coverage", 0.0)),
        "target_coverage_std": float(np.std(cov_vals)) if cov_vals else 0.0,
        "nontarget_suppression_mean": float(res.get("nontarget_suppression", 0.0)),
        "nontarget_suppression_std": float(np.std(sup_vals)) if sup_vals else 0.0,
        "non_target_ratio_mean": float(np.mean(ntr_vals)) if ntr_vals else 0.0,
        "non_target_ratio_std": float(np.std(ntr_vals)) if ntr_vals else 0.0,
        "total_spread_mean": float(np.mean(spr_vals)) if spr_vals else 0.0,
        "total_spread_std": float(np.std(spr_vals)) if spr_vals else 0.0,
        "target_influence_mean": float(res.get("target_influence", 0.0)),
        "nontarget_influence_mean": float(res.get("nontarget_influence", 0.0)),
        "runtime_sec_mean": float(res.get("time", 0.0)),
        "runtime_sec_std": float(np.std(times)) if times else 0.0,
        "num_repeats": ABLATION_REPEATS,
        "num_success": sum(1 for r in runs if r.get("ok", False)),
        "seed_selection": "best_of_repeats_by_final_fitness",
        "best_run_index": best_idx,
        "best_run_fitness": best_fitness,
    }


def _ablation_summary_json_entry(
    algorithm: str,
    res: Dict[str, Any],
    runs: List[Dict[str, Any]],
    hypergraph: Hypergraph,
    target_nodes: Set,
    budget_effective: int,
) -> Dict[str, Any]:
    entry = _ablation_summary_row(
        algorithm,
        res,
        runs,
        hypergraph=hypergraph,
        target_nodes=target_nodes,
        budget_effective=budget_effective,
    )
    entry["seeds"] = _to_original_ids(hypergraph, list(res.get("seeds", [])))
    return entry


class _StdoutTee:
    """将 stdout 同时写入终端与日志文件。"""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, data: str) -> None:
        for stream in self._streams:
            stream.write(data)
            stream.flush()

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()


def save_ablation_experiment_results(
    *,
    exp_dir: str,
    script_path: str,
    run_started_at: str,
    run_finished_at: str,
    data_file: str,
    hypergraph_stem: str,
    hypergraph: Hypergraph,
    target_nodes: Set,
    method_used: str,
    target_method_choice: str,
    user_budget: float,
    budget_mode: str,
    budget_effective: int,
    grouped_histories: Dict[str, List[Dict[str, Any]]],
    grouped_runs: Dict[str, List[Dict[str, Any]]],
    avg_histories: Dict[str, Dict[str, Any]],
    results: Dict[str, Dict[str, Any]],
) -> str:
    """将消融实验完整结果写入 exp_results/Ablation/{hypergraph_stem}/。"""
    figures_dir = os.path.join(exp_dir, "figures")
    seeds_dir = os.path.join(exp_dir, "seeds")
    conv_runs_dir = os.path.join(exp_dir, "convergence_runs")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(seeds_dir, exist_ok=True)
    os.makedirs(conv_runs_dir, exist_ok=True)

    target_ids_orig = _to_original_ids(
        hypergraph, sorted(target_nodes, key=lambda x: (str(type(x)), str(x)))
    )
    target_ratio = len(target_nodes) / hypergraph.node_count if hypergraph.node_count else 0.0

    _write_json(
        os.path.join(exp_dir, "run_meta.json"),
        {
            "run_started_at": run_started_at,
            "run_finished_at": run_finished_at,
            "script_name": os.path.basename(script_path),
            "script_path": os.path.abspath(script_path),
            "script_sha256": _file_sha256(script_path),
            "primary_experiment_script": PRIMARY_EXPERIMENT_SCRIPT,
            "primary_experiment_script_path": os.path.abspath(
                os.path.join(_ablation_script_dir(), PRIMARY_EXPERIMENT_SCRIPT)
            ),
            "primary_experiment_script_sha256": _file_sha256(
                os.path.join(_ablation_script_dir(), PRIMARY_EXPERIMENT_SCRIPT)
            ),
            "data_file": os.path.abspath(data_file),
            "hypergraph_stem": hypergraph_stem,
            "exp_dir": os.path.abspath(exp_dir),
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "ablation_base_seed": ABLATION_BASE_SEED,
            "parallel_workers_env": os.environ.get("HG_IM_MAX_WORKERS", ""),
            "parallel_workers_actual_limit": _max_parallel_workers(5 * ABLATION_REPEATS),
        },
    )

    max_ratio = 0.3 if target_method_choice == "1" else None
    top_ratio = 0.5 if target_method_choice == "2" else None
    _write_json(
        os.path.join(exp_dir, "experiment_config.json"),
        {
            "user_budget_k": user_budget,
            "budget_determination_mode": (
                "direct_node_count" if budget_mode == "a" else "graph_node_percentage"
            ),
            "budget_input_value": user_budget,
            "effective_budget_k": budget_effective,
            "budget_rounding": "max(1, round(node_count * percentage / 100))",
            "budget_overflow_policy": "reject_above_target_count_for_targetnode_variant",
            "target_method_choice": target_method_choice,
            "target_method_name": method_used,
            "target_max_ratio": max_ratio,
            "target_top_ratio": top_ratio,
            "Tr1": ABLATION_TR1,
            "Tr2": ABLATION_TR2,
            "lambda": 1.0,
            "ablation_repeats": ABLATION_REPEATS,
            "ga_max_generations": ABLATION_MAX_GENERATIONS,
            "ga_pop_size": ABLATION_POP_SIZE,
            "original_init_ga": {
                "initialization": "uniform_random",
                "crossover_prob": ABLATION_CROSSOVER_PROB,
                "mutation_prob": ABLATION_MUTATION_PROB,
                "tournament_size": ABLATION_TOURNAMENT_SIZE,
                "elitism": True,
                "elite_ratio": 0.05,
                "population_update": "ceil_elites_fill_remaining",
                "adaptive_operators": False,
            },
            "init_ga_init": {
                "initialization": "HyperGraph_IM_ImprovedGA.initialize_population (uniform + degree_pref + neighbor_pref)",
                "crossover_prob": ABLATION_CROSSOVER_PROB,
                "mutation_prob": ABLATION_MUTATION_PROB,
                "tournament_size": ABLATION_TOURNAMENT_SIZE,
                "elitism": True,
                "elite_ratio": 0.05,
                "population_update": "ceil_elites_fill_remaining",
                "adaptive_operators": False,
            },
            "init_adaptive_ga": {
                "initialization": "HyperGraph_IM_ImprovedGA.initialize_population (uniform + degree_pref + neighbor_pref)",
                "adaptive_crossover_mutation_probabilities": True,
                "mutation": "random",
                "tournament_size": ABLATION_TOURNAMENT_SIZE,
                "elitism": True,
                "elite_ratio": 0.05,
                "population_update": "ceil_elites_fill_remaining",
            },
            "improved_ga": {
                "implementation": "HyperGraph_IM_ImprovedGA.run_genetic_algorithm",
                "max_generations": ABLATION_MAX_GENERATIONS,
                "pop_size": ABLATION_POP_SIZE,
                "tournament_size": ABLATION_TOURNAMENT_SIZE,
            },
            "improved_ga_targetnode": {
                "implementation": "HyperGraph_IM_ImprovedGA.run_genetic_algorithm",
                "crossover_repair": "unused_target_nodes_uniform",
                "max_generations": ABLATION_MAX_GENERATIONS,
                "pop_size": ABLATION_POP_SIZE,
                "tournament_size": ABLATION_TOURNAMENT_SIZE,
            },
            "paired_seed_rule": "common_seed = ablation_base_seed + effective_budget_k * 100 + run_index",
            "seed_selection_policy": "best_of_repeats_by_final_fitness",
        },
    )

    _write_json(
        os.path.join(exp_dir, "ablation_algorithms.json"),
        {
            "GA": (
                "Uniform random initialization; tournament selection; two-point crossover "
                f"(p={ABLATION_CROSSOVER_PROB}); simple mutation (p={ABLATION_MUTATION_PROB}); "
                "shared ceil(0.05*P) elitism; no adaptive operators."
            ),
            "GA-Init": (
                "Same operators as GA; initialization uses "
                "HyperGraph_IM_ImprovedGA.initialize_population "
                "(uniform + degree-preference + neighbor-preference mix)."
            ),
            "GA-Init-Adaptive": (
                "GA-Init with adaptive crossover and mutation probabilities; "
                "mutation remains random."
            ),
            "CSG-GA": (
                "HyperGraph_IM_ImprovedGA.improved_genetic_algorithm "
                "with target-neighbor-aware mutation. Crossover repair keeps the "
                "first occurrence of each hypergraph node and fills vacancies "
                "uniformly without replacement from any unused hypergraph node."
            ),
            "CSG-GA-TargetNode": (
                "Same operators as CSG-GA. Crossover repair still keeps the "
                "first occurrence of each hypergraph node, but fills vacancies "
                "uniformly without replacement from unused target nodes."
            ),
        },
    )

    _write_json(os.path.join(exp_dir, "hypergraph_stats.json"), _hypergraph_stats_dict(hypergraph))

    _write_json(
        os.path.join(exp_dir, "target_nodes.json"),
        {
            "target_ids": target_ids_orig,
            "count": len(target_nodes),
            "ratio": target_ratio,
            "method": method_used,
        },
    )
    with open(os.path.join(exp_dir, "target_nodes.txt"), "w", encoding="utf-8") as f:
        for tid in target_ids_orig:
            f.write(f"{tid}\n")

    if hypergraph.use_mapping:
        _write_json(
            os.path.join(exp_dir, "node_id_mapping.json"),
            node_mapping_payload(hypergraph),
        )

    _write_json(
        os.path.join(exp_dir, "metrics_definition.json"),
        {
            "fitness": "target_coverage - lambda * non_target_ratio",
            "target_coverage": "target_influence / |T|",
            "nontarget_suppression": "1 - nontarget_influence / |T_bar|",
            "non_target_ratio": "nontarget_influence / |T_bar|",
            "total_spread": "(target_influence + nontarget_influence) / |V|",
            "lambda": 1.0,
            "propagation_model": "deterministic linear threshold (activation_rule)",
            "thresholds": "node: ceil(degree*Tr2), hyperedge: ceil(hdegree*Tr1)",
        },
    )

    algo_order = ("GA", "GA-Init", "GA-Init-Adaptive", "CSG-GA", "CSG-GA-TargetNode")
    summary_fields = [
        "algorithm",
        "fitness_mean",
        "fitness_std",
        "target_coverage_mean",
        "target_coverage_std",
        "nontarget_suppression_mean",
        "nontarget_suppression_std",
        "non_target_ratio_mean",
        "non_target_ratio_std",
        "total_spread_mean",
        "total_spread_std",
        "target_influence_mean",
        "nontarget_influence_mean",
        "runtime_sec_mean",
        "runtime_sec_std",
        "num_repeats",
        "num_success",
        "seed_selection",
        "best_run_index",
        "best_run_fitness",
    ]
    summary_rows = [
        _ablation_summary_row(
            algo,
            results[algo],
            grouped_runs[algo],
            hypergraph=hypergraph,
            target_nodes=target_nodes,
            budget_effective=budget_effective,
        )
        for algo in algo_order
    ]
    _write_csv(os.path.join(exp_dir, "ablation_summary.csv"), summary_fields, summary_rows)
    _write_json(
        os.path.join(exp_dir, "ablation_summary.json"),
        {
            algo: _ablation_summary_json_entry(
                algo,
                results[algo],
                grouped_runs[algo],
                hypergraph,
                target_nodes,
                budget_effective,
            )
            for algo in algo_order
        },
    )

    base_f = float(results["GA"].get("fitness", 0.0))
    imp_rows: List[Dict[str, Any]] = []
    for variant in ("GA-Init", "GA-Init-Adaptive", "CSG-GA", "CSG-GA-TargetNode"):
        var_f = float(results[variant].get("fitness", 0.0))
        if base_f > 0:
            rel = (var_f - base_f) / base_f * 100.0
        else:
            rel = None
        imp_rows.append(
            {
                "variant": variant,
                "baseline": "GA",
                "baseline_fitness_mean": base_f,
                "variant_fitness_mean": var_f,
                "relative_improvement_pct": rel,
            }
        )
    adaptive_f = float(results["GA-Init-Adaptive"].get("fitness", 0.0))
    imp_f = float(results["CSG-GA"].get("fitness", 0.0))
    if adaptive_f > 0:
        imp_rows.append(
            {
                "variant": "CSG-GA",
                "baseline": "GA-Init-Adaptive",
                "baseline_fitness_mean": adaptive_f,
                "variant_fitness_mean": imp_f,
                "relative_improvement_pct": (imp_f - adaptive_f) / adaptive_f * 100.0,
            }
        )
    else:
        imp_rows.append(
            {
                "variant": "CSG-GA",
                "baseline": "GA-Init-Adaptive",
                "baseline_fitness_mean": adaptive_f,
                "variant_fitness_mean": imp_f,
                "relative_improvement_pct": None,
            }
        )
    nontarget_f = float(results["CSG-GA-TargetNode"].get("fitness", 0.0))
    if imp_f > 0:
        imp_rows.append(
            {
                "variant": "CSG-GA-TargetNode",
                "baseline": "CSG-GA",
                "baseline_fitness_mean": imp_f,
                "variant_fitness_mean": nontarget_f,
                "relative_improvement_pct": (nontarget_f - imp_f) / imp_f * 100.0,
            }
        )
    else:
        imp_rows.append(
            {
                "variant": "CSG-GA-TargetNode",
                "baseline": "CSG-GA",
                "baseline_fitness_mean": imp_f,
                "variant_fitness_mean": nontarget_f,
                "relative_improvement_pct": None,
            }
        )
    _write_csv(
        os.path.join(exp_dir, "improvement_over_original.csv"),
        [
            "variant",
            "baseline",
            "baseline_fitness_mean",
            "variant_fitness_mean",
            "relative_improvement_pct",
        ],
        imp_rows,
    )

    run_csv_names = {
        "GA": "ga_runs.csv",
        "GA-Init": "ga_init_runs.csv",
        "GA-Init-Adaptive": "ga_init_adaptive_runs.csv",
        "CSG-GA": "improved_ga_runs.csv",
        "CSG-GA-TargetNode": "improved_ga_targetnode_runs.csv",
    }
    all_run_rows: List[Dict[str, Any]] = []
    for algo in algo_order:
        detail_rows = _ablation_run_detail_rows(
            hypergraph,
            target_nodes,
            grouped_runs[algo],
            algorithm=algo,
            budget_effective=budget_effective,
        )
        _write_csv(
            os.path.join(exp_dir, run_csv_names[algo]),
            ABLATION_REPEAT_RUN_CSV_FIELDS,
            detail_rows,
        )
        all_run_rows.extend(detail_rows)
        _save_ablation_per_run_seed_files(
            os.path.join(seeds_dir, algo),
            hypergraph=hypergraph,
            algorithm=algo,
            budget_k=budget_effective,
            runs=grouped_runs[algo],
        )
    if all_run_rows:
        _write_csv(
            os.path.join(exp_dir, "ablation_all_runs.csv"),
            ABLATION_ALL_RUNS_CSV_FIELDS,
            all_run_rows,
        )

    conv_mean_rows: List[Dict[str, Any]] = []
    for algo in algo_order:
        best_series = _average_history_field(grouped_histories.get(algo) or [], "best_fitness")
        avg_series = _average_history_field(grouped_histories.get(algo) or [], "avg_fitness")
        for gen_idx, bf in enumerate(best_series):
            row: Dict[str, Any] = {
                "algorithm": algo,
                "generation": gen_idx + 1,
                "best_fitness_mean": float(bf),
            }
            if gen_idx < len(avg_series):
                row["avg_fitness_mean"] = float(avg_series[gen_idx])
            conv_mean_rows.append(row)
    if conv_mean_rows:
        _write_csv(
            os.path.join(exp_dir, "convergence_mean.csv"),
            ["algorithm", "generation", "best_fitness_mean", "avg_fitness_mean"],
            conv_mean_rows,
        )

    conv_run_fields = ["generation", "best_fitness", "avg_fitness"]
    for algo in algo_order:
        histories = grouped_histories.get(algo) or []
        for run_i, hist in enumerate(histories):
            run_best = hist.get("best_fitness") or []
            run_avg = hist.get("avg_fitness") or []
            run_rows: List[Dict[str, Any]] = []
            for gen_idx, bf in enumerate(run_best):
                row = {"generation": gen_idx + 1, "best_fitness": float(bf)}
                if gen_idx < len(run_avg):
                    row["avg_fitness"] = float(run_avg[gen_idx])
                run_rows.append(row)
            if run_rows:
                _write_csv(
                    os.path.join(conv_runs_dir, f"{algo}_run_{run_i}.csv"),
                    conv_run_fields,
                    run_rows,
                )

    for algo in algo_order:
        runs = grouped_runs[algo]
        res = results[algo]
        best_idx = _best_run_index(runs)
        _write_seed_file(
            os.path.join(seeds_dir, f"{algo}.txt"),
            algorithm=algo,
            budget_k=budget_effective,
            seed_ids=_to_original_ids(hypergraph, list(res.get("seeds", []))),
            seed_selection="best_of_repeats_by_final_fitness",
            num_repeats=ABLATION_REPEATS,
            fitness_mean=float(res.get("fitness", 0.0)),
            fitness_std=float(res.get("std_fitness", 0.0)),
            best_run_index=best_idx,
            best_run_fitness=float(runs[best_idx].get("final_fitness", 0.0)) if runs else 0.0,
        )

    failed_runs: List[Dict[str, Any]] = []
    for algo in algo_order:
        for run in grouped_runs[algo]:
            if not run.get("ok", False):
                failed_runs.append(
                    {
                        "algorithm": algo,
                        "run_index": int(run.get("run_index", 0)),
                        "common_seed": int(run.get("common_seed", 0)),
                        "error": str(run.get("error", "") or ""),
                        "traceback": str(run.get("traceback", "") or ""),
                    }
                )
    if failed_runs:
        _write_json(os.path.join(exp_dir, "failed_runs.json"), {"runs": failed_runs})

    readme_path = os.path.join(exp_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(f"# Ablation experiment: {hypergraph_stem}\n\n")
        f.write(f"- Data: `{data_file}`\n")
        budget_mode_text = (
            "direct node count" if budget_mode == "a" else "percentage of all graph nodes"
        )
        f.write(
            f"- Budget determination: {budget_mode_text}; "
            f"input: {user_budget}, effective k: {budget_effective}\n"
        )
        f.write(f"- Target method: {method_used}\n")
        f.write(f"- Thresholds Tr1={ABLATION_TR1}, Tr2={ABLATION_TR2}\n")
        f.write(f"- Repeats per algorithm: {ABLATION_REPEATS}\n")
        f.write(f"- Started: {run_started_at}\n")
        f.write(f"- Finished: {run_finished_at}\n\n")
        f.write(
            "Main tables: `ablation_summary.csv`, `improvement_over_original.csv`, "
            "`ablation_all_runs.csv`.\n"
        )
        f.write(
            "Per-run tables: `ga_runs.csv`, `ga_init_runs.csv`, "
            "`ga_init_adaptive_runs.csv`, `improved_ga_runs.csv`, "
            "`improved_ga_targetnode_runs.csv`.\n"
        )
        f.write("Convergence: `convergence_mean.csv`, `convergence_runs/`.\n")
        f.write("Seeds: `seeds/<algorithm>.txt` (best run), `seeds/<algorithm>/run_XX.txt` (each repeat).\n")
        f.write("Figures: `figures/`.\n")

    return exp_dir


def get_user_input_ablation() -> Tuple[str, float, str, str]:
    """
    与 main.py 中 get_user_input 一致的数据文件策略：扫描项目目录下 .csv/.txt，
    通过「请输入数据文件路径:」输入文件名或绝对路径；再选择种子节点预算确定方式。
    """
    print("\n=== 消融实验参数配置 ===")

    # 1. 数据文件（与 main.py：项目目录 + 扫描列表 + 路径解析）
    base_dir = _project_data_dir()
    print("\n1. 数据文件配置")
    print(f"请将数据文件放在本程序所在目录：\n  {base_dir}")
    print("请输入该目录下已存在的 .csv 或 .txt 文件名（也可输入完整绝对路径）。")
    listed = _list_data_files_in_project(base_dir)
    if listed:
        print("当前目录下检测到的数据文件（可直接输入文件名）：")
        for i, name in enumerate(listed, 1):
            print(f"  {i}. {name}")

    data_file = ""
    while True:
        raw_in = input("请输入数据文件路径: ")
        resolved = _resolve_user_data_path(raw_in, base_dir)
        if resolved:
            data_file = resolved
            break
        s = raw_in.strip().strip('"').strip("'")
        if not s:
            print("输入为空，请重新输入。")
            continue
        ext = os.path.splitext(s)[1].lower()
        if ext not in (".csv", ".txt"):
            print("仅支持扩展名为 .csv 或 .txt 的文件，请重新输入。")
            continue
        print("未找到该文件。请确认文件已放入上述目录，且文件名或路径正确。")

    print("\n2. 种子节点预算配置")
    print("请选择种子节点预算确定方式：")
    print("  a. 直接输入种子节点数")
    print("  b. 按全图节点数的百分比计算")
    while True:
        budget_mode = input("请输入选择 (a/b): ").strip().lower()
        if budget_mode in ("a", "b"):
            break
        print("输入无效，请输入 a 或 b。")

    while True:
        try:
            if budget_mode == "a":
                budget = float(int(input("请输入种子节点预算 k (正整数，推荐 10-50): ")))
            else:
                budget = float(input("请输入全图节点数百分比 (大于0且不超过100，如10代表10%): "))
            if budget_mode == "a" and budget > 0:
                break
            if budget_mode == "b" and 0 < budget <= 100:
                break
            print("直接输入的预算必须是正整数；百分比必须大于0且不超过100")
        except ValueError:
            print("请输入有效数字")

    print("\n3. 目标节点定义方式")
    print("请选择目标节点定义方式：")
    print("  1. 谱聚类/社区发现方法（默认，eigengap 自动确定 K；选取不超过总节点数30%的最大社区）")
    print("  2. 超度排名前50%方法（选择所有节点中超度排行前50%的节点）")
    target_method_choice = input("请输入选择 (1/2，直接回车默认1): ").strip()
    if target_method_choice not in ("1", "2"):
        if target_method_choice:
            print("输入无效，将默认使用谱聚类/社区发现方法。")
        target_method_choice = "1"

    return data_file, budget, target_method_choice, budget_mode


# ---------------------------------------------------------------------------
# 主实验
# ---------------------------------------------------------------------------
def _resolve_ablation_budget(node_count: int, target_count: int,
                             budget: float, budget_mode: str) -> int:
    """Use the primary percentage rounding and reject incompatible five-way runs."""
    if isinstance(budget, bool):
        raise ValueError("budget must be a finite positive number")
    try:
        value = float(budget)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("budget must be a finite positive number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("budget must be a finite positive number")
    if budget_mode == "b":
        effective = percentage_seed_budget(node_count, value)
    elif budget_mode == "a":
        if not value.is_integer():
            raise ValueError("direct budget must be a positive integer")
        effective = int(value)
    else:
        raise ValueError("budget_mode must be 'a' (count) or 'b' (percentage)")
    if effective > node_count:
        raise ValueError("seed budget exceeds hypergraph node count")
    if effective > target_count:
        raise ValueError(
            "The five-way ablation includes CSG-GA-TargetNode, whose target-only "
            "crossover repair requires k <= |T|. Requested k={} exceeds |T|={}; "
            "choose a smaller budget explicitly. No budget was silently changed."
            .format(effective, target_count))
    return effective


def run_ablation_experiment(
    data_file: str,
    budget: float,
    target_method_choice: str = "1",
    budget_mode: str = "a",
) -> None:
    """
    加载数据、定义目标；五种 GA 变体各独立运行 ABLATION_REPEATS 次，
    指标取均值；收敛曲线对 best_fitness 按代取平均后合并为一张图。
    同一 run_idx 下五种算法共用 common_seed = ABLATION_BASE_SEED + b_eff * 100 + run_idx，
    以保证同次重复内随机起点一致、消融更公平。
    """
    run_started_at = datetime.datetime.now().isoformat(timespec="seconds")
    hypergraph_stem = os.path.splitext(os.path.basename(data_file))[0].strip() or "dataset"
    exp_dir = _ablation_exp_dir(hypergraph_stem)
    os.environ["HG_IM_ERROR_DIR"] = os.path.join(exp_dir, "errors")
    os.makedirs(exp_dir, exist_ok=True)
    figures_dir = os.path.join(exp_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    _log_file = open(os.path.join(exp_dir, "console_log.txt"), "w", encoding="utf-8")
    _orig_stdout = sys.stdout
    sys.stdout = _StdoutTee(_orig_stdout, _log_file)
    try:

        print("=" * 60)
        print("消融实验：GA vs GA-Init vs GA-Init-Adaptive vs CSG-GA vs CSG-GA-TargetNode")
        print("=" * 60)
        print(
            f"数据文件: {data_file}, 预算输入={budget}, "
            f"预算确定方式={'直接输入节点数' if budget_mode == 'a' else '按全图节点百分比'}, "
            f"每算法独立重复 {ABLATION_REPEATS} 次（指标均值，收敛曲线按代平均）"
        )
        print(f"结果目录: {exp_dir}")

        hypergraph = load_hypergraph_from_file(data_file, has_attributes=False)
        print(f"超图: {hypergraph.node_count} 节点, {hypergraph.edge_count} 超边")

        if target_method_choice == "2":
            print("使用超度排名前50%方法定义目标节点集...")
            target_nodes, method_used = define_target_top_hyperdegree(hypergraph, top_ratio=0.5)
        else:
            print("使用谱聚类/社区发现方法定义目标节点集...")
            target_nodes, method_used = define_target_simple(hypergraph, max_ratio=0.3)
        print(f"目标定义: {method_used}, |T|={len(target_nodes)}")

        if not target_nodes or len(target_nodes) >= hypergraph.node_count:
            raise ValueError("目标节点必须为非空真子集：0 < |T| < |V|，否则覆盖—抑制指标未定义")

        b_eff = _resolve_ablation_budget(hypergraph.node_count, len(target_nodes), budget, budget_mode)
        print(f"实际种子预算: k={b_eff}（不自动截断预算）")

        hypergraph.compute_thresholds(Tr1=ABLATION_TR1, Tr2=ABLATION_TR2)

        # ---------- 五种 GA 变体 × N（并行调度） ----------
        ablation_tasks: List[Tuple] = []
        ga_options = _ablation_ga_options()
        for algorithm_key in ("GA", "GA-Init", "GA-Init-Adaptive", "CSG-GA", "CSG-GA-TargetNode"):
            for run_idx in range(ABLATION_REPEATS):
                common_seed = ABLATION_BASE_SEED + b_eff * 100 + run_idx
                ablation_tasks.append(
                    (run_idx, algorithm_key, hypergraph, target_nodes, b_eff, common_seed, ga_options)
                )

        ablation_results = _run_parallel_tasks(
            _run_ablation_ga_worker,
            ablation_tasks,
            "AblationGA",
        )

        grouped_histories: Dict[str, List[Dict[str, Any]]] = {
            "GA": [],
            "GA-Init": [],
            "GA-Init-Adaptive": [],
            "CSG-GA": [],
            "CSG-GA-TargetNode": [],
        }
        grouped_runs: Dict[str, List[Dict[str, Any]]] = {
            "GA": [],
            "GA-Init": [],
            "GA-Init-Adaptive": [],
            "CSG-GA": [],
            "CSG-GA-TargetNode": [],
        }

        expected_algorithms = ("GA", "GA-Init", "GA-Init-Adaptive", "CSG-GA", "CSG-GA-TargetNode")
        for algorithm_key in expected_algorithms:
            require_successful_runs(
                [r for r in ablation_results if r.get("algorithm") == algorithm_key],
                ABLATION_REPEATS, "Ablation_" + algorithm_key,
                numeric_fields=("final_fitness", "time"), require_history=True,
                expected_budget=b_eff, allowed_nodes=hypergraph.nodes,
            )
        if any(r.get("algorithm") not in expected_algorithms for r in ablation_results):
            raise RuntimeError("Unexpected ablation algorithm result; no summary was produced")

        algorithm_order = {
            "GA": 0,
            "GA-Init": 1,
            "GA-Init-Adaptive": 2,
            "CSG-GA": 3,
            "CSG-GA-TargetNode": 4,
        }
        for run_result in sorted(
            ablation_results,
            key=lambda r: (
                algorithm_order.get(str(r.get("algorithm", "")), 99),
                int(r.get("index", 0)),
            ),
        ):
            algorithm_key = str(run_result.get("algorithm", "UnknownGA"))
            run_idx = int(run_result.get("index", 0))
            if algorithm_key not in grouped_runs:
                print(f"    警告: 未知算法结果 {algorithm_key}，已跳过。")
                continue

            ok = bool(run_result.get("ok", False))
            if not ok:
                print(
                    f"    警告: [{algorithm_key}] 第 {run_idx + 1}/{ABLATION_REPEATS} 次失败: "
                    f"{run_result.get('error', '未知错误')}"
                )
                history = {"best_fitness": [], "final_fitness": 0.0}
                seeds = []
                final_fitness = 0.0
                elapsed = 0.0
                run_error = str(run_result.get("error", "未知错误") or "")
                run_traceback = str(run_result.get("traceback", "") or "")
            else:
                history = run_result.get("history", {"best_fitness": []})
                seeds = run_result.get("seeds", [])
                final_fitness = float(run_result.get("final_fitness", 0.0))
                elapsed = float(run_result.get("time", 0.0))
                run_error = ""
                run_traceback = ""
                print(
                    f"  [{algorithm_key}] 第 {run_idx + 1}/{ABLATION_REPEATS} 次完成 | "
                    f"final_fitness={final_fitness:.4f} | time={elapsed:.2f}s"
                )

            grouped_histories[algorithm_key].append(history)
            grouped_runs[algorithm_key].append(
                {
                    "run_index": run_idx,
                    "common_seed": _common_seed_for_run(b_eff, run_idx),
                    "effective_budget_k": b_eff,
                    "seeds": seeds,
                    "final_fitness": final_fitness,
                    "time": elapsed,
                    "ok": ok,
                    "error": run_error,
                    "traceback": run_traceback,
                }
            )

        orig_histories = grouped_histories["GA"]
        init_histories = grouped_histories["GA-Init"]
        adaptive_histories = grouped_histories["GA-Init-Adaptive"]
        imp_histories = grouped_histories["CSG-GA"]
        nontarget_histories = grouped_histories["CSG-GA-TargetNode"]
        orig_runs = grouped_runs["GA"]
        init_runs = grouped_runs["GA-Init"]
        adaptive_runs = grouped_runs["GA-Init-Adaptive"]
        imp_runs = grouped_runs["CSG-GA"]
        nontarget_runs = grouped_runs["CSG-GA-TargetNode"]

        avg_orig_hist = _average_convergence_histories(orig_histories)
        avg_init_hist = _average_convergence_histories(init_histories)
        avg_adaptive_hist = _average_convergence_histories(adaptive_histories)
        avg_imp_hist = _average_convergence_histories(imp_histories)
        avg_nontarget_hist = _average_convergence_histories(nontarget_histories)
        plot_ablation_convergence_combined(
            {
                "GA": avg_orig_hist,
                "GA-Init": avg_init_hist,
                "GA-Init-Adaptive": avg_adaptive_hist,
                "CSG-GA": avg_imp_hist,
                "CSG-GA-TargetNode": avg_nontarget_hist,
            },
            hypergraph_stem=hypergraph_stem,
            save_path=os.path.join(figures_dir, "ablation_convergence_combined.png"),
        )

        results: Dict[str, Dict[str, Any]] = {
            "GA": _aggregate_runs_to_result(hypergraph, target_nodes, orig_runs, b_eff),
            "GA-Init": _aggregate_runs_to_result(hypergraph, target_nodes, init_runs, b_eff),
            "GA-Init-Adaptive": _aggregate_runs_to_result(
                hypergraph, target_nodes, adaptive_runs, b_eff
            ),
            "CSG-GA": _aggregate_runs_to_result(hypergraph, target_nodes, imp_runs, b_eff),
            "CSG-GA-TargetNode": _aggregate_runs_to_result(
                hypergraph, target_nodes, nontarget_runs, b_eff
            ),
        }

        plot_ablation_algorithm_bars(
            results,
            hypergraph_stem=hypergraph_stem,
            save_path=os.path.join(figures_dir, "ablation_algorithm_comparison.png"),
        )

        run_finished_at = datetime.datetime.now().isoformat(timespec="seconds")
        script_path = os.path.abspath(__file__)
        save_ablation_experiment_results(
            exp_dir=exp_dir,
            script_path=script_path,
            run_started_at=run_started_at,
            run_finished_at=run_finished_at,
            data_file=data_file,
            hypergraph_stem=hypergraph_stem,
            hypergraph=hypergraph,
            target_nodes=target_nodes,
            method_used=method_used,
            target_method_choice=target_method_choice,
            user_budget=budget,
            budget_mode=budget_mode,
            budget_effective=b_eff,
            grouped_histories=grouped_histories,
            grouped_runs=grouped_runs,
            avg_histories={
                "GA": avg_orig_hist,
                "GA-Init": avg_init_hist,
                "GA-Init-Adaptive": avg_adaptive_hist,
                "CSG-GA": avg_imp_hist,
                "CSG-GA-TargetNode": avg_nontarget_hist,
            },
            results=results,
        )
        print(f"\n完整实验结果已写入: {exp_dir}")

        print("\n" + "=" * 60)
        print("消融结果汇总（适应度为多次运行均值 ± 标准差）")
        print("=" * 60)
        print(
            f"{'算法':<24} {'适应度':<22} {'目标覆盖率':<12} {'非目标抑制率':<14} {'时间(s)':<10}"
        )
        print("-" * 84)
        for name in ("GA", "GA-Init", "GA-Init-Adaptive", "CSG-GA", "CSG-GA-TargetNode"):
            r = results[name]
            std_f = float(r.get("std_fitness", 0.0))
            fit_str = f"{r['fitness']:.4f}±{std_f:.4f}"
            print(
                f"{name:<24} {fit_str:<22} {r['target_coverage']:<12.4f} "
                f"{r['nontarget_suppression']:<14.4f} {r['time']:<10.2f}"
            )

        base_f = results["GA"]["fitness"]
        init_f = results["GA-Init"]["fitness"]
        adaptive_f = results["GA-Init-Adaptive"]["fitness"]
        imp_f = results["CSG-GA"]["fitness"]
        nontarget_f = results["CSG-GA-TargetNode"]["fitness"]
        if base_f > 0:
            init_pct = (init_f - base_f) / base_f * 100.0
            adaptive_pct = (adaptive_f - base_f) / base_f * 100.0
            imp_pct = (imp_f - base_f) / base_f * 100.0
            nontarget_pct = (nontarget_f - base_f) / base_f * 100.0
            print(f"\nGA-Init 相对 GA 适应度提升（基于均值）: {init_pct:+.2f}%")
            print(f"GA-Init-Adaptive 相对 GA 适应度提升（基于均值）: {adaptive_pct:+.2f}%")
            print(f"CSG-GA 相对 GA 适应度提升（基于均值）: {imp_pct:+.2f}%")
            print(f"CSG-GA-TargetNode 相对 GA 适应度提升（基于均值）: {nontarget_pct:+.2f}%")
            if adaptive_f > 0:
                imp_vs_adaptive_pct = (imp_f - adaptive_f) / adaptive_f * 100.0
                print(
                    "CSG-GA 相对 GA-Init-Adaptive 适应度提升（基于均值）: "
                    f"{imp_vs_adaptive_pct:+.2f}%"
                )
            if imp_f > 0:
                nontarget_vs_imp_pct = (nontarget_f - imp_f) / imp_f * 100.0
                print(
                    "CSG-GA-TargetNode 相对 CSG-GA 适应度提升（基于均值）: "
                    f"{nontarget_vs_imp_pct:+.2f}%"
                )
        else:
            print("\nGA 适应度均值为 0，不计算提升率")

        print(
            "\n输出目录: "
            f"{exp_dir}\n"
            "  - ablation_summary.csv / ablation_summary.json\n"
            "  - ga_runs.csv / ga_init_runs.csv / ga_init_adaptive_runs.csv / "
            "improved_ga_runs.csv / improved_ga_targetnode_runs.csv\n"
            "  - convergence_mean.csv, convergence_runs/\n"
            "  - seeds/, figures/, console_log.txt, README.md"
        )

        sys.stdout = _orig_stdout
        _log_file.close()
    finally:
        sys.stdout = _orig_stdout
        _log_file.close()


if __name__ == "__main__":
    print("=" * 60)
    print("消融实验：GA vs GA-Init vs GA-Init-Adaptive vs CSG-GA vs CSG-GA-TargetNode（交互式）")
    print("=" * 60)

    # 无参数时：与 main.py 一样，先选择数据文件再输入预算 k
    # 有参数时：python basicGA.py <数据文件> <k> 快速运行
    if len(sys.argv) >= 3:
        data_file = sys.argv[1]
        budget = float(int(sys.argv[2]))
        budget_mode = "a"
        target_method_choice = sys.argv[3].strip() if len(sys.argv) >= 4 else "1"
        if target_method_choice not in ("1", "2"):
            print("命令行目标节点定义方式无效，将默认使用谱聚类/社区发现方法。")
            target_method_choice = "1"
        print(f"命令行模式: 数据文件={data_file}, k={budget}\n")
    else:
        data_file, budget, target_method_choice, budget_mode = get_user_input_ablation()

    run_ablation_experiment(data_file, budget, target_method_choice, budget_mode)
