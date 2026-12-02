import random
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import matplotlib

# 无图形界面时不能弹窗。Agg 只把图写进文件，不连接显示器。
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from collections import deque, defaultdict
import math
import time
import warnings
from typing import List, Tuple, Set, Dict, Any, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigs
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import networkx as nx
from matplotlib.colors import ListedColormap
import matplotlib.cm as cm
import argparse
import csv
import sys
import hashlib
import zlib
import json
import datetime
import shutil
import platform
# Subdirectory entry points find the shared support module without PYTHONPATH.
from pathlib import Path as _SupportPath
for _support_parent in _SupportPath(__file__).resolve().parents:
    if (_support_parent / 'experiment_support.py').is_file():
        if str(_support_parent) not in sys.path:
            sys.path.insert(0, str(_support_parent))
        break
from experiment_support import (ExperimentRunError, require_successful_runs, make_run_directory, node_mapping_payload, percentage_seed_budget)

# Keep numerical warnings visible; failed experiments must be investigated.


def _configure_matplotlib_fonts() -> None:
    """
    配置无衬线字体与负号显示，减轻中文轴标签/图例的方框乱码。
    需在 plt.style.use(...) 之后再次调用，以免样式覆盖 font.sans-serif。
    """
    try:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [
            "Arial",
            "Helvetica",
            "Microsoft YaHei",
            "SimHei",
            "SimSun",
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            "PingFang SC",
            "Arial Unicode MS",
            "DejaVu Sans",
        ]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass


_configure_matplotlib_fonts()


JOURNAL_DPI = 1200
JOURNAL_TWO_COLUMN_WIDTH = 7.08  # 180 mm, close to Elsevier/Nature double-column artwork width.
JOURNAL_PANEL_HEIGHT = 3.15
GA_MAX_GENERATIONS = 200  # CSG-GA 固定演化代数
PSO_MAX_ITERATIONS = 200  # PSO 基线固定迭代次数（与 GA 对齐）
PSO_POP_SIZE = 128  # PSO 粒子数（与 GA 种群规模对齐）
# 三种文献对比算法的预先规定参数。λ 与 CSG-GA 同为 1，候选范围同为全图。
HEDV_BETA = 0.01
HYPERIM_RR_PER_GROUP = 2000
HYPERIM_PROBABILITY_MODE = "paper_ln_capped"
HYPERIM_REPEATS = 30
TCI_L = 7
TCI_ELL = 2
TCI_CANDIDATE_POLICY = "all"
TARGETED_BASELINE_LAMBDA = 1.0
JOURNAL_COLOR_CYCLE = (
    "#D55E00",  # vermillion
    "#0072B2",  # blue
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#6A3D9A",  # purple
    "#8C564B",  # brown
    "#4D4D4D",  # dark gray
)
JOURNAL_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "h")
ALGORITHM_COLOR_MAP = {
    "CSG-GA": "#D55E00",
    "GA": "#56B4E9",
    "RA": "#7F7F7F",
    "HD": "#0072B2",
    "NC": "#8C564B",
    "PR": "#6A3D9A",
    "AHD": "#009E73",
    "ANC": "#CC79A7",
    "APR": "#E69F00",
    "PSO": "#000000",
    "HEDV-Greedy-T": "#007A99",
    "HyperIM-SS-T": "#AA3377",
    "TCI-Projection": "#994F00",
}
ALGORITHM_MARKER_MAP = {
    "CSG-GA": "*",
    "GA": ">",
    "RA": "o",
    "HD": "s",
    "NC": "X",
    "PR": "^",
    "AHD": "D",
    "ANC": "P",
    "APR": "v",
    "PSO": "h",
    "HEDV-Greedy-T": "p",
    "HyperIM-SS-T": "d",
    "TCI-Projection": "<",
}
ALGORITHM_LINESTYLE_MAP = {
    "CSG-GA": "-",
    "GA": (0, (7, 1)),
    "RA": "--",
    "HD": "-.",
    "NC": (0, (4, 1, 1, 1)),
    "PR": ":",
    "AHD": (0, (5, 2)),
    "ANC": (0, (1, 1)),
    "APR": (0, (3, 1, 1, 1)),
    "PSO": (0, (6, 2)),
    "HEDV-Greedy-T": (0, (2, 1)),
    "HyperIM-SS-T": (0, (1, 1, 4, 1)),
    "TCI-Projection": (0, (8, 2, 1, 2)),
}
ALGORITHM_LABEL_MAP = {
    "CSG-GA": "CSG-GA",
    "GA": "GA",
    "RA": "RA",
    "HD": "HD",
    "NC": "NC",
    "PR": "PR",
    "AHD": "AHD",
    "ANC": "ANC",
    "APR": "APR",
    "PSO": "PSO",
    "HEDV-Greedy-T": "HEDV-Greedy-T",
    "HyperIM-SS-T": "HyperIM-SS-T",
    "TCI-Projection": "TCI-Projection",
}


def _apply_publication_style() -> None:
    """Apply a restrained Nature/Elsevier-style plotting baseline."""
    plt.style.use("default")
    _configure_matplotlib_fonts()
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.65,
            "axes.labelcolor": "#222222",
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "axes.titleweight": "regular",
            "axes.titlepad": 2,
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "font.size": 7,
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "figure.dpi": 180,
            "lines.linewidth": 1.25,
            "lines.markersize": 4.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": JOURNAL_DPI,
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
        }
    )


def _save_publication_figure(fig: Any, save_path: Optional[str], *, pad_inches: float = 0.03) -> None:
    """Save publication artwork at high resolution with embedded TrueType fonts."""
    if save_path:
        fig.savefig(
            save_path,
            dpi=JOURNAL_DPI,
            bbox_inches="tight",
            pad_inches=pad_inches,
            facecolor="white",
        )
        root, _ = os.path.splitext(save_path)
        fig.savefig(
            f"{root}.pdf",
            bbox_inches="tight",
            pad_inches=pad_inches,
            facecolor="white",
        )


def _algorithm_color(name: str, idx: int) -> str:
    return ALGORITHM_COLOR_MAP.get(name, JOURNAL_COLOR_CYCLE[idx % len(JOURNAL_COLOR_CYCLE)])


def _algorithm_marker(name: str, idx: int) -> str:
    return ALGORITHM_MARKER_MAP.get(name, JOURNAL_MARKERS[idx % len(JOURNAL_MARKERS)])


def _algorithm_linestyle(name: str, idx: int) -> Any:
    fallback = ("-", "--", "-.", ":", (0, (5, 2)), (0, (3, 1, 1, 1)))
    return ALGORITHM_LINESTYLE_MAP.get(name, fallback[idx % len(fallback)])


def _algorithm_label(name: str) -> str:
    return ALGORITHM_LABEL_MAP.get(name, name)


def _baseline_seed_offset(algorithm_name: str) -> int:
    """与旧版一致：用算法名生成互不相同的种子偏移，实现每算法隔离随机源。"""
    return zlib.adler32(algorithm_name.encode("utf-8")) % 10000


# ============================== 并行执行配置（标准库） ==============================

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
    """固定最多 30 个并行进程；任务数更少时按任务数取值。"""
    configured_limit = 30
    if task_count > 0:
        configured_limit = min(configured_limit, task_count)

    env_limit = os.environ.get("HG_IM_MAX_WORKERS", "").strip()
    if env_limit:
        try:
            configured_limit = max(1, min(configured_limit, int(env_limit)))
        except ValueError:
            print(f"警告: HG_IM_MAX_WORKERS={env_limit!r} 无效，已忽略。")

    return max(1, configured_limit)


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
                    results[pos] = {"ok": False, "index": pos, "error": str(exc)}
    except Exception as exc:
        print(f"    警告: 进程池启动失败，{task_label} 将退回串行执行: {exc}")
        return [task_func(args) for args in task_args]

    return [res for res in results if res is not None]


def _run_baseline_repeat_worker(args: Tuple) -> Dict[str, Any]:
    """RA/PSO 单次重复任务。"""
    index, func_name, hypergraph, target_nodes, budget, kwargs, seed = args
    try:
        random.seed(seed)
        np.random.seed(seed)
        res = globals()[func_name](hypergraph, target_nodes, budget, **kwargs)
        res = dict(res)
        res["ok"] = bool(res.get("ok", True))
        res["index"] = index
        return res
    except Exception as exc:
        import traceback

        return {
            "ok": False,
            "index": index,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def _run_improved_ga_repeat_worker(args: Tuple) -> Dict[str, Any]:
    """CSG-GA 单次重复任务，返回原聚合逻辑需要的全部指标。"""
    index, hypergraph, target_nodes, budget, verbose_ga, seed = args
    try:
        random.seed(seed)
        np.random.seed(seed)

        start_time = time.time()
        best_seeds, history = improved_genetic_algorithm(
            hypergraph,
            target_nodes,
            budget,
            max_generations=None,
            pop_size=None,
            verbose=verbose_ga,
        )
        running_time = time.time() - start_time

        final_target, final_nontarget = evaluate_influence(hypergraph, best_seeds, target_nodes)
        final_fitness = compute_fitness(
            final_target,
            final_nontarget,
            len(target_nodes),
            len(hypergraph.nodes) - len(target_nodes),
            lam=1.0,
        )

        coverage = final_target / len(target_nodes) if target_nodes else 0.0
        if target_nodes and len(hypergraph.nodes) > len(target_nodes):
            suppression = 1.0 - final_nontarget / (len(hypergraph.nodes) - len(target_nodes))
        else:
            suppression = 0.0
        total_spread = (final_target + final_nontarget) / len(hypergraph.nodes) if hypergraph.nodes else 0.0

        return {
            "ok": True,
            "index": index,
            "seeds": best_seeds,
            "history": history,
            "fitness": float(final_fitness),
            "coverage": float(coverage),
            "suppression": float(suppression),
            "total_spread": float(total_spread),
            "time": float(running_time),
            "target_influence": float(final_target),
            "nontarget_influence": float(final_nontarget),
        }
    except Exception as exc:
        import traceback

        return {
            "ok": False,
            "index": index,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def _run_original_ga_repeat_worker(args: Tuple) -> Dict[str, Any]:
    """原始 GA 单次重复任务。指标字段与 CSG-GA 重复任务一致，便于同一套聚合。"""
    index, hypergraph, target_nodes, budget, verbose_ga, seed = args
    try:
        random.seed(seed)
        np.random.seed(seed)

        start_time = time.time()
        best_seeds, history = run_genetic_algorithm(
            hypergraph,
            target_nodes,
            budget,
            max_generations=GA_MAX_GENERATIONS,
            pop_size=128,
            verbose=verbose_ga,
            initializer="uniform",
            adaptive=False,
            mutation="uniform",
            crossover_prob=0.9,
            mutation_prob=0.1,
            tournament_size=3,
        )
        running_time = time.time() - start_time

        final_target, final_nontarget = evaluate_influence(hypergraph, best_seeds, target_nodes)
        final_fitness = compute_fitness(
            final_target,
            final_nontarget,
            len(target_nodes),
            len(hypergraph.nodes) - len(target_nodes),
            lam=1.0,
        )

        coverage = final_target / len(target_nodes) if target_nodes else 0.0
        if target_nodes and len(hypergraph.nodes) > len(target_nodes):
            suppression = 1.0 - final_nontarget / (len(hypergraph.nodes) - len(target_nodes))
        else:
            suppression = 0.0
        total_spread = (final_target + final_nontarget) / len(hypergraph.nodes) if hypergraph.nodes else 0.0

        return {
            "ok": True,
            "index": index,
            "seeds": best_seeds,
            "history": history,
            "fitness": float(final_fitness),
            "coverage": float(coverage),
            "suppression": float(suppression),
            "total_spread": float(total_spread),
            "time": float(running_time),
            "target_influence": float(final_target),
            "nontarget_influence": float(final_nontarget),
        }
    except Exception as exc:
        import traceback

        return {
            "ok": False,
            "index": index,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


# ============================== 1. 超图数据结构 ==============================

class NodeStruct:
    """节点数据结构，支持文本节点ID（字段名与 hypergraph_propagation 对齐）"""

    def __init__(self, node_id):
        self.id = node_id
        self.State = False  # 是否被激活
        self.Subcritical = False  # 亚临界标记（与线性传播模型一致）
        self.Activenum = 0  # 节点周围激活的超边数
        self.Threshold = 0  # 节点阈值
        self.Degree = 0  # 节点的超度
        self.Edgeinfo_id = []  # 关联的超边ID
        self.Mark = False  # 标记是否已处理
        self.attributes = {}  # 节点属性（用于属性驱动目标定义）
        self.target_neighbors = None  # 目标邻居数（预计算，None表示未计算）
        self.is_numeric = isinstance(node_id, (int, float))  # 是否为数值ID


class EdgeStruct:
    """超边数据结构（字段名与 hypergraph_propagation 对齐）"""

    def __init__(self, edge_id):
        self.id = edge_id
        self.State = False  # 是否被激活
        self.Subcritical = False  # 亚临界标记
        self.Activenum = 0  # 超边中激活的节点数
        self.Threshold = 0  # 超边阈值
        self.Hdegree = 0  # 超边的超度（包含节点数）
        self.Nodeinfo_id = []  # 超边中的节点ID
        self.Nodeinfo_state = []  # 超边中各位置节点的激活标记


class Hypergraph:
    """Hypergraph with a collision-free, reversible integer node namespace.

    All node arguments to add_node/add_edge are original IDs. Algorithms use
    the integer IDs returned by add_node or get_internal_id. Integer and text
    IDs (for example 1 and "1") are distinct. Numeric 1 and 1.0 denote the same
    original ID, as in Python dictionaries.
    """

    def __init__(self):
        self.nodes = {}
        self.edges = {}
        self.node_count = 0
        self.edge_count = 0
        self.has_attributes = False
        self.all_node_ids = set()
        self.node_id_mapping = {}
        self.reverse_mapping = {}
        self.use_mapping = False

    @staticmethod
    def _validate_id(value, label):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (str, int, float, np.integer, np.floating)):
            raise ValueError("%s must be a string or a finite number" % label)
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("%s must not be empty" % label)
        elif not isinstance(value, (int, np.integer)) and not math.isfinite(value):
            raise ValueError("%s must be finite" % label)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        return value

    def add_node(self, node_id, attributes: Optional[Dict] = None):
        original_id = self._validate_id(node_id, "node ID")
        if original_id not in self.node_id_mapping:
            internal_id = self.node_count
            self.node_id_mapping[original_id] = internal_id
            self.reverse_mapping[internal_id] = original_id
            self.nodes[internal_id] = NodeStruct(internal_id)
            self.all_node_ids.add(internal_id)
            self.node_count += 1
            self.use_mapping = True
        internal_id = self.node_id_mapping[original_id]
        if attributes:
            self.nodes[internal_id].attributes.update(attributes)
            self.has_attributes = True
        return internal_id

    def get_original_id(self, internal_id):
        return self.reverse_mapping[internal_id]

    def get_internal_id(self, original_id):
        return self.node_id_mapping[original_id]

    def add_edge(self, edge_id, node_ids: List, weight: float = 1.0):
        """Add one unit-weight set-valued edge; invalid input is rejected atomically."""
        edge_id = self._validate_id(edge_id, "edge ID")
        if edge_id in self.edges:
            raise ValueError("duplicate edge ID: %r" % (edge_id,))
        if not isinstance(weight, (int, float, np.integer, np.floating)) or weight != 1.0:
            raise ValueError("this implementation supports only unit-weight hyperedges")
        original_ids = [self._validate_id(v, "node ID") for v in node_ids]
        if not original_ids:
            raise ValueError("hyperedge %r has no members" % (edge_id,))
        if len(set(original_ids)) != len(original_ids):
            raise ValueError("hyperedge %r contains duplicate members" % (edge_id,))
        internal_ids = [self.add_node(v) for v in original_ids]
        edge = EdgeStruct(edge_id)
        edge.Nodeinfo_id = internal_ids
        edge.Hdegree = len(internal_ids)
        edge.Nodeinfo_state = [0] * edge.Hdegree
        self.edges[edge_id] = edge
        self.edge_count += 1
        for internal_id in internal_ids:
            node = self.nodes[internal_id]
            node.Edgeinfo_id.append(edge_id)
            node.Degree += 1

    def compute_thresholds(self, Tr1: float = 0.15, Tr2: float = 0.6):
        """Use exact decimal-ratio ceilings, avoiding binary-float off-by-one."""
        from decimal import Decimal

        for label, ratio in (("Tr1", Tr1), ("Tr2", Tr2)):
            if isinstance(ratio, (bool, np.bool_)) or not isinstance(ratio, (int, float, np.integer, np.floating)) or not math.isfinite(ratio) or not 0 <= ratio <= 1:
                raise ValueError("%s must be a finite ratio in [0, 1]" % label)
        # Interpret the exposed decimal parameter literally: e.g. 100 * 0.07
        # is exactly 7, not the binary floating-point value 7.000000000000001.
        edge_num, edge_den = Decimal(str(Tr1)).as_integer_ratio()
        node_num, node_den = Decimal(str(Tr2)).as_integer_ratio()
        for node in self.nodes.values():
            node.Threshold = (node.Degree * node_num + node_den - 1) // node_den
        for edge in self.edges.values():
            edge.Threshold = (edge.Hdegree * edge_num + edge_den - 1) // edge_den

    def reset(self):
        for node in self.nodes.values():
            node.State = False
            node.Mark = False
            node.Activenum = 0
            node.Subcritical = False
        for edge in self.edges.values():
            edge.State = False
            edge.Activenum = 0
            edge.Subcritical = False
            edge.Nodeinfo_state = [0] * edge.Hdegree


# ============================== 2. 数据加载和超图构建 ==============================
def load_hypergraph_from_file(filename: str, has_attributes: bool = False) -> Hypergraph:
    """Load a graph, preserving parse errors for callers instead of exiting Python."""
    if os.path.splitext(filename)[1].lower() == '.csv':
        return load_hypergraph_from_csv(filename, has_attributes)
    return load_hypergraph_from_txt(filename, has_attributes)


def load_hypergraph_from_csv(filename: str, has_attributes: bool = False) -> Hypergraph:
    """Detect two-column edge/node CSV or wide edge/member CSV."""
    with open(filename, 'r', encoding='utf-8-sig', newline='') as handle:
        rows = (row for row in csv.reader(handle) if any(c.strip() for c in row))
        first = next(rows, None)
        if first is None:
            return Hypergraph()
        header = tuple(c.strip().lower() for c in first)
        long_header = header in {('edge_id', 'node_id'), ('hyperedge_id', 'node_id'), ('edge', 'node')}
        wide_rows = len(first) > 2 or (not long_header and any(len(row) > 2 for row in rows))
    if len(first) == 1 and not wide_rows:
        return load_hypergraph_from_txt(filename, has_attributes)
    if wide_rows:
        return load_hypergraph_from_csv_wide_format(filename)
    return load_hypergraph_from_csv_long_format(filename)


def load_hypergraph_from_csv_long_format(filename: str) -> Hypergraph:
    """Read edge_id,node_id pairs, with an optional exact named header.

    Repeated incidences are input errors, not additional degree contributions.
    Row/member order is retained to make the integer ID mapping reproducible.
    """
    graph = Hypergraph()
    edge_to_nodes = {}
    seen_pairs = set()
    first_data_row = True
    with open(filename, 'r', encoding='utf-8-sig', newline='') as handle:
        for row_num, row in enumerate(csv.reader(handle), 1):
            if not row or not any(c.strip() for c in row):
                continue
            fields = [c.strip() for c in row]
            if first_data_row:
                first_data_row = False
                if tuple(c.lower() for c in fields) in {
                        ('edge_id', 'node_id'), ('hyperedge_id', 'node_id'), ('edge', 'node')}:
                    continue
            try:
                if len(fields) != 2:
                    raise ValueError("expected exactly two columns: edge_id,node_id")
                edge_id, node_id = [_parse_data_id(c) for c in fields]
                if (edge_id, node_id) in seen_pairs:
                    raise ValueError("duplicate edge/node incidence")
                seen_pairs.add((edge_id, node_id))
                edge_to_nodes.setdefault(edge_id, []).append(node_id)
            except ValueError as exc:
                raise ValueError("%s:%d: %s" % (filename, row_num, exc)) from exc
    for edge_id, members in edge_to_nodes.items():
        graph.add_edge(edge_id, members)
    return graph


def load_hypergraph_from_csv_wide_format(filename: str) -> Hypergraph:
    """Read one edge per row: edge_id,node_1,node_2,... ."""
    graph = Hypergraph()
    first_data_row = True
    with open(filename, 'r', encoding='utf-8-sig', newline='') as handle:
        for row_num, row in enumerate(csv.reader(handle), 1):
            if not row or not any(c.strip() for c in row):
                continue
            fields = [c.strip() for c in row]
            if first_data_row:
                first_data_row = False
                if fields[0].lower() in ('edge_id', 'hyperedge_id'):
                    continue
            try:
                edge_id = _parse_data_id(fields[0])
                members = [_parse_data_id(member)
                           for cell in fields[1:] for member in cell.split('|') if member.strip()]
                graph.add_edge(edge_id, members)
            except ValueError as exc:
                raise ValueError("%s:%d: %s" % (filename, row_num, exc)) from exc
    return graph


def load_hypergraph_from_txt(filename: str, has_attributes: bool = False) -> Hypergraph:
    """Read edge_id node_1 node_2 ... [| key:value ...], rejecting malformed rows."""
    graph = Hypergraph()
    with open(filename, 'r', encoding='utf-8-sig') as handle:
        for line_num, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            try:
                edge_part, _, attr_part = line.partition('|') if has_attributes else (line, '', '')
                parts = edge_part.split()
                if len(parts) < 2:
                    raise ValueError("expected an edge ID and at least one node ID")
                edge_id = _parse_data_id(parts[0])
                members = [_parse_data_id(value) for value in parts[1:]]
                attributes = {}
                for attribute in attr_part.split():
                    if ':' not in attribute:
                        raise ValueError("expected key:value attribute")
                    key, value = attribute.split(':', 1)
                    if not key or not value:
                        raise ValueError("attribute key and value must be nonempty")
                    try:
                        value = float(value) if any(c in value.lower() for c in '.e') else int(value)
                    except ValueError:
                        pass
                    attributes[key] = value
                graph.add_edge(edge_id, members)
                for member in members:
                    graph.add_node(member, attributes)
            except ValueError as exc:
                raise ValueError("%s:%d: %s" % (filename, line_num, exc)) from exc
    return graph


# ============================== 3. 目标节点集定义 ==============================


def build_incidence_matrix(hypergraph: Hypergraph) -> Tuple[csr_matrix, Dict, Dict]:
    """Build H and its explicit row/column ID maps, including mixed-type edge IDs."""
    node_idx = {node_id: i for i, node_id in enumerate(sorted(hypergraph.nodes))}
    edge_ids = sorted(hypergraph.edges, key=lambda value: (type(value).__name__, str(value)))
    edge_idx = {edge_id: i for i, edge_id in enumerate(edge_ids)}
    rows, cols = [], []
    for edge_id, edge in hypergraph.edges.items():
        for node_id in edge.Nodeinfo_id:
            rows.append(node_idx[node_id])
            cols.append(edge_idx[edge_id])
    values = np.ones(len(rows), dtype=float)
    H = csr_matrix((values, (rows, cols)), shape=(len(node_idx), len(edge_idx)))
    return H, node_idx, edge_idx


# ---------- 谱聚类（eigengap自动选K，限制最大聚类数，返回聚类列表） ----------
def spectral_clustering(hypergraph: Hypergraph, max_clusters: int = 8) -> List[List]:
    """Deterministic normalized hypergraph spectral clustering.

    Small graphs use the symmetric dense solver; large graphs use eigsh with
    a fixed start vector. Solver failures propagate and are never relabelled
    as a successful spectral run. max_clusters=1 explicitly requests one group.
    """
    if isinstance(max_clusters, bool) or not isinstance(max_clusters, (int, np.integer)) or max_clusters < 1:
        raise ValueError("max_clusters must be a positive integer")
    n_nodes = len(hypergraph.nodes)
    if n_nodes == 0:
        return []
    if n_nodes == 1 or max_clusters == 1:
        return [sorted(hypergraph.nodes)]
    L, node_idx = _normalized_hypergraph_laplacian(hypergraph)
    count = min(max_clusters + 1, n_nodes)
    if n_nodes <= 256 or count >= n_nodes:
        eigenvalues, eigenvectors = np.linalg.eigh(L.toarray())
    else:
        from scipy.sparse.linalg import eigsh
        v0 = np.random.RandomState(42).normal(size=n_nodes)
        eigenvalues, eigenvectors = eigsh(L, k=count, which='SM', v0=v0, tol=1e-10)
    order = np.argsort(eigenvalues)
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    if not np.all(np.isfinite(eigenvalues)) or not np.all(np.isfinite(eigenvectors)):
        raise RuntimeError("spectral eigensolver returned non-finite values")
    optimal_k = _select_spectral_cluster_count(eigenvalues, max_clusters, n_nodes)
    embedding = eigenvectors[:, :optimal_k].real
    row_norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    embedding = np.divide(embedding, row_norms, out=np.zeros_like(embedding), where=row_norms > 0)
    labels = KMeans(n_clusters=optimal_k, random_state=42, n_init=20, max_iter=500).fit_predict(embedding)
    clusters = [[] for _ in range(optimal_k)]
    for node_id, idx in node_idx.items():
        clusters[int(labels[idx])].append(node_id)
    if any(not group for group in clusters):
        raise RuntimeError("spectral embedding produced fewer distinct communities than requested")
    # Stable label ordering also makes equal-size target-community ties deterministic.
    clusters.sort(key=lambda group: tuple(group))
    print("谱聚类完成，自动选择聚类数: %d" % optimal_k)
    return clusters


def fallback_clustering(hypergraph: Hypergraph, n_clusters: int) -> List[List]:
    """降级聚类方法（基于节点度）"""
    print("使用降级聚类方法...")

    if n_clusters <= 1:
        return [list(hypergraph.nodes.keys())]

    # 按节点度排序
    nodes_by_degree = sorted(hypergraph.nodes.keys(),
                             key=lambda x: hypergraph.nodes[x].Degree,
                             reverse=True)

    # 简单划分
    clusters = []
    cluster_size = len(nodes_by_degree) // n_clusters

    for i in range(n_clusters):
        start = i * cluster_size
        end = start + cluster_size if i < n_clusters - 1 else len(nodes_by_degree)
        clusters.append(nodes_by_degree[start:end])

    return clusters


# ---------- 目标节点定义（按社区大小选择，不超过比例限制） ----------
def define_target_simple(hypergraph: Hypergraph,
                         max_ratio: float = 0.3) -> Tuple[Set, str]:
    """仅使用谱聚类方法定义目标节点（按社区大小选择，不超过比例限制）；K 由 eigengap 自动确定。"""
    # 谱聚类
    clusters = spectral_clustering(hypergraph, max_clusters=8)

    if not clusters:
        print("谱聚类未返回有效聚类，返回空集")
        return set(), "failed"

    total_nodes = len(hypergraph.nodes)
    max_size = int(total_nodes * max_ratio)

    # 选择大小不超过max_size的最大聚类
    valid_clusters = [c for c in clusters if len(c) <= max_size]
    if valid_clusters:
        # 选择节点数最多的有效聚类
        best_cluster = max(valid_clusters, key=len)
    else:
        # 所有聚类都超过max_size，选择最接近max_size的聚类
        best_cluster = min(clusters, key=lambda c: abs(len(c) - max_size))
    target_nodes = set(best_cluster)

    print(f"使用谱方法定义目标节点，数量: {len(target_nodes)} (比例={len(target_nodes) / total_nodes:.2f})")
    return target_nodes, "spectral-improved"


def define_target_top_hyperdegree(hypergraph: Hypergraph,
                                  top_ratio: float = 0.5) -> Tuple[Set, str]:
    """按节点超度排序，选择超度排名前 top_ratio 的节点作为目标节点。"""
    total_nodes = len(hypergraph.nodes)
    if total_nodes == 0:
        print("超图中没有节点，返回空目标节点集")
        return set(), "top-hyperdegree-50%"

    target_size = max(1, int(math.ceil(total_nodes * top_ratio)))
    ranked_nodes = sorted(
        hypergraph.nodes.keys(),
        key=lambda node_id: (hypergraph.nodes[node_id].Degree, str(node_id)),
        reverse=True
    )
    target_nodes = set(ranked_nodes[:target_size])

    print(f"使用超度排名前{top_ratio * 100:.0f}%方法定义目标节点，数量: {len(target_nodes)} "
          f"(比例={len(target_nodes) / total_nodes:.2f})")
    return target_nodes, "top-hyperdegree-50%"


# ============================== 4. 传播模型 ==============================

def activation_rule(hypergraph: Hypergraph, seed_nodes: List, verbose: bool = False) -> Tuple[int, List, List]:
    """Compute the monotone threshold closure, including zero-threshold vertices/edges."""
    hypergraph.reset()
    active_nodes, active_edges = [], []
    node_queue, edge_queue = deque(), deque()

    def activate_node(node_id):
        node = hypergraph.nodes[node_id]
        if not node.State:
            node.State = node.Mark = True
            node.Subcritical = False
            active_nodes.append(node_id)
            node_queue.append(node_id)

    def activate_edge(edge_id):
        edge = hypergraph.edges[edge_id]
        if not edge.State:
            edge.State = True
            edge.Subcritical = False
            active_edges.append(edge_id)
            edge_queue.append(edge_id)

    for node_id in seed_nodes:
        if node_id not in hypergraph.nodes:
            if verbose:
                print("警告: 种子节点 %r 不在超图中" % (node_id,))
            continue
        activate_node(node_id)
    for node_id, node in hypergraph.nodes.items():
        if node.Threshold == 0:
            activate_node(node_id)
    for edge_id, edge in hypergraph.edges.items():
        if edge.Threshold == 0:
            activate_edge(edge_id)

    while node_queue or edge_queue:
        while node_queue:
            node_id = node_queue.popleft()
            for edge_id in hypergraph.nodes[node_id].Edgeinfo_id:
                edge = hypergraph.edges[edge_id]
                edge.Activenum += 1
                if not edge.State:
                    if edge.Activenum >= edge.Threshold:
                        activate_edge(edge_id)
                    else:
                        edge.Subcritical = edge.Activenum + 1 == edge.Threshold
        while edge_queue:
            edge_id = edge_queue.popleft()
            for node_id in hypergraph.edges[edge_id].Nodeinfo_id:
                node = hypergraph.nodes[node_id]
                node.Activenum += 1
                if not node.State:
                    if node.Activenum >= node.Threshold:
                        activate_node(node_id)
                    else:
                        node.Subcritical = node.Activenum + 1 == node.Threshold
    for edge in hypergraph.edges.values():
        edge.Nodeinfo_state = [int(hypergraph.nodes[v].State) for v in edge.Nodeinfo_id]
    if verbose:
        print("传播结束，总激活节点数: %d, 激活超边数: %d" % (len(active_nodes), len(active_edges)))
    return len(active_nodes), active_nodes, active_edges


# ---------- 单次确定性传播评估----------
def evaluate_influence(hypergraph: Hypergraph, seed_nodes: List,
                       target_nodes: Optional[Set] = None,
                       verbose: bool = False) -> Tuple[int, int]:
    """单次确定性传播评估，返回目标节点激活数和非目标节点激活数"""
    activated_count, activated_nodes, _ = activation_rule(hypergraph, seed_nodes, verbose=verbose)
    if target_nodes is None:
        target_nodes = set()
    target_influence = len([n for n in activated_nodes if n in target_nodes])
    nontarget_influence = activated_count - target_influence
    return target_influence, nontarget_influence


# ---------- 适应度函数：目标覆盖率 - λ * 非目标激活率 ----------
def compute_fitness(
    target_influence: int,
    nontarget_influence: int,
    total_target: int,
    total_nontarget: int,
    lam: float = 1.0,
) -> float:
    """
    适应度函数：目标覆盖率 - λ * 非目标激活率

    其中 λ 默认为 1（按“全网激活时适应度为 0”的策略标定）。
    """
    if total_target <= 0 or total_nontarget <= 0:
        return 0.0
    coverage = target_influence / total_target
    penalty = lam * (nontarget_influence / total_nontarget)
    return coverage - penalty


# ============================== 5. CSG-GA ==============================

def safe_exp(value: float) -> float:
    """安全的指数函数，防止溢出"""
    # 限制指数值的范围
    if value > 700:  # exp(700) 约等于 10^304，接近浮点数上限
        return float('inf')
    elif value < -700:  # exp(-700) 接近0
        return 0.0
    else:
        return math.exp(value)


def probabilistic_sampling(candidates: List, scores: Dict,
                           k: int, temperature: float = 1.0) -> List:
    """Sample without replacement using the requested positive softmax tau.

    Score normalization uses the ORIGINAL candidate range throughout the draw.
    Recenter on the remaining maximum and recompute the sum after each removal:
    this supports tiny temperatures without overflow, cancellation, or short
    seed sets when the previously dominant candidates have been removed.
    """
    k = _validate_ga_integer(k, "k", 0)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    remaining = list(candidates)
    if len(set(remaining)) != len(remaining):
        raise ValueError("candidates must contain distinct nodes")
    values = [float(scores.get(node_id, 0)) for node_id in remaining]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("sampling scores must be finite")
    if not remaining or k == 0:
        return []
    if len(remaining) <= k:
        return sorted(remaining, key=lambda node_id: scores.get(node_id, 0), reverse=True)
    minimum, maximum = min(values), max(values)
    if maximum == minimum:
        return random.sample(remaining, k)

    # Scaling first also avoids overflow for finite scores near +/- float max.
    scale = max(abs(minimum), abs(maximum))
    scaled = [value / scale for value in values]
    span = max(scaled) - min(scaled)
    selected = []
    previous_peak = None
    weights = []
    for _ in range(k):
        peak = max(scaled)
        if peak != previous_peak:
            weights = [math.exp(((value - peak) / span) / temperature) for value in scaled]
            previous_peak = peak
        total = math.fsum(weights)  # At least one weight is exactly 1.
        draw = random.random() * total
        cumulative = 0.0
        chosen = max(i for i, weight in enumerate(weights) if weight > 0)
        for i, weight in enumerate(weights):
            cumulative += weight
            if draw < cumulative:
                chosen = i
                break
        selected.append(remaining.pop(chosen))
        scaled.pop(chosen)
        weights.pop(chosen)
    return selected


def initialize_individual(hypergraph: Hypergraph, target_nodes: Set,
                          budget: int, strategy: str = "uniform",
                          temperature: float = 1.0,
                          neighbor_counts: Optional[Dict] = None) -> List:
    """Sample k distinct nodes from V, using the requested initialization rule."""
    k = _validate_seed_budget(hypergraph, budget)
    all_nodes = sorted(hypergraph.all_node_ids)
    target_set = set(target_nodes)
    if not target_set.issubset(hypergraph.nodes):
        raise ValueError("target_nodes contains nodes outside the hypergraph")
    if strategy == "degree_pref":
        d_max = max((node.Degree for node in hypergraph.nodes.values()), default=0)
        scores = {node_id: (d_max + 1 if node_id in target_set else 0)
                  + hypergraph.nodes[node_id].Degree for node_id in all_nodes}
    elif strategy == "neighbor_pref":
        counts = (_target_neighbor_counts(hypergraph, target_set)
                  if neighbor_counts is None else neighbor_counts)
        n_max = max(counts.values(), default=0)
        scores = {node_id: (n_max + 1 if node_id in target_set else 0)
                  + counts.get(node_id, 0) for node_id in all_nodes}
    else:
        return random.sample(all_nodes, k)
    return probabilistic_sampling(all_nodes, scores, k, temperature)


def initialize_population(hypergraph: Hypergraph, target_nodes: Set,
                          budget: int, pop_size: int) -> List[List]:
    """Mix three initialization strategies, with run-local target counts."""
    _validate_seed_budget(hypergraph, budget)
    pop_size = _validate_ga_integer(pop_size, "pop_size")
    counts = _target_neighbor_counts(hypergraph, target_nodes)
    population = []
    strategies = ["uniform", "degree_pref", "neighbor_pref"]
    for strategy in strategies:
        n_individuals = pop_size // 3
        if strategy == strategies[-1]:
            n_individuals = pop_size - len(population)
        for _ in range(n_individuals):
            temperature = random.uniform(0.1, 1.0)
            population.append(initialize_individual(
                hypergraph, target_nodes, budget, strategy, temperature,
                neighbor_counts=counts))
    return population


def fitness_function(
    hypergraph: Hypergraph,
    individual: List,
    target_nodes: Set,
    lam: float = 1.0,
    verbose: bool = False,
) -> float:
    """分式适应度函数，使用单次确定性传播评估"""
    # 对个体进行排序，消除顺序对传播的影响
    individual = sorted(individual)
    # 检查个体中的节点是否都在超图中
    valid_individual = [node_id for node_id in individual if node_id in hypergraph.nodes]

    if len(valid_individual) < len(individual):
        print(
            f"警告: 个体包含无效节点，从{len(individual)}个节点中移除{len(individual) - len(valid_individual)}个无效节点")
        individual = valid_individual

    if not individual:
        return 0.0

    target_influence, nontarget_influence = evaluate_influence(
        hypergraph, individual, target_nodes, verbose=verbose
    )
    fitness = compute_fitness(
        target_influence,
        nontarget_influence,
        len(target_nodes),
        len(hypergraph.nodes) - len(target_nodes),
        lam=lam,
    )
    return fitness


def jaccard_similarity(set1: Set, set2: Set) -> float:
    """计算Jaccard相似度"""
    if not set1 and not set2:
        return 1.0
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0.0


def compute_population_convergence(population: List[List], sample_pairs: Optional[int] = None) -> float:
    """Estimate mean Jaccard similarity using distinct unordered pairs (Eq. 13)."""
    n = len(population)
    if n <= 1:
        return 0.0
    total_pairs = n * (n - 1) // 2
    node_sets = [set(individual) for individual in population]
    if sample_pairs is None:
        ranks = range(total_pairs)
    else:
        sample_pairs = _validate_ga_integer(sample_pairs, "sample_pairs")
        ranks = (range(total_pairs) if sample_pairs >= total_pairs
                 else random.sample(range(total_pairs), sample_pairs))
    total_similarity = 0.0
    pairs_count = 0
    for rank in ranks:
        # Decode a rank in (0,1),(0,2),...,(n-2,n-1) without an O(n^2) list.
        low, high = 0, n - 1
        while low + 1 < high:
            mid = (low + high) // 2
            preceding = mid * (2 * n - mid - 1) // 2
            if preceding <= rank:
                low = mid
            else:
                high = mid
        i = low
        j = i + 1 + rank - i * (2 * n - i - 1) // 2
        total_similarity += jaccard_similarity(node_sets[i], node_sets[j])
        pairs_count += 1
    return total_similarity / pairs_count


# ---------- 改进6：自适应交叉变异概率 ----------
def adaptive_probabilities(convergence: float,
                           pc_min: float = 0.5, pc_max: float = 0.9,
                           pm_min: float = 0.1, pm_max: float = 0.5) -> Tuple[float, float]:
    """自适应调整交叉和变异概率"""
    convergence = max(0, min(1, convergence))

    pc = pc_min + (pc_max - pc_min) * (1 - convergence)
    pm = pm_min + (pm_max - pm_min) * convergence

    return pc, pm


# ---------- 改进7：两点交叉（经典） + 修复重复 ----------
def crossover(parent1: List, parent2: List, hypergraph: Hypergraph,
              target_nodes: Set, use_uniform: bool = False) -> Tuple[List, List]:
    """Two distinct boundaries in [0,k], then common duplicate repair.

    Including k makes the final locus reachable. A one-gene chromosome swaps
    its only locus; an empty chromosome remains empty.
    """
    k = _validate_seed_budget(hypergraph, len(parent1), allow_zero=True)
    p1 = _repair_seed_individual(parent1, hypergraph, target_nodes, k)
    p2 = _repair_seed_individual(parent2, hypergraph, target_nodes, k)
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
    return (repair_crossover(child1, p1, p2, hypergraph, target_nodes),
            repair_crossover(child2, p1, p2, hypergraph, target_nodes))


def repair_crossover(child: List, parent1: List, parent2: List,
                     hypergraph: Hypergraph, target_nodes: Set) -> List:
    """Common valid, distinct seed repair used by every GA variant."""
    return _repair_seed_individual(child, hypergraph, target_nodes, len(parent1))


def repair_individual_legacy(individual: List, hypergraph: Hypergraph,
                             target_nodes: Set) -> List:
    """Backward-compatible entry point for the common seed repair."""
    return _repair_seed_individual(individual, hypergraph, target_nodes, len(individual))


def intelligent_mutation(individual: List, hypergraph: Hypergraph,
                         target_nodes: Set,
                         neighbor_counts: Optional[Dict] = None) -> List:
    """Replace a weak gene using distinct target-neighbour scores (Eqs. 16-17)."""
    result = _repair_seed_individual(individual, hypergraph, target_nodes, len(individual))
    if not result:
        return result
    members = set(result)
    candidates = sorted((set(target_nodes) & set(hypergraph.nodes)) - members)
    if not candidates:
        candidates = sorted(set(hypergraph.nodes) - members)
    if not candidates:
        # At k=|V| there is no valid replacement; keep the seed set intact.
        return result
    counts = (_target_neighbor_counts(hypergraph, target_nodes)
              if neighbor_counts is None else neighbor_counts)
    weights = [1.0 / (counts.get(node_id, 0) + 1) for node_id in result]
    mutation_index = random.choices(range(len(result)), weights=weights, k=1)[0]
    scores = {node_id: counts.get(node_id, 0) for node_id in candidates}
    replacement = probabilistic_sampling(candidates, scores, 1, temperature=0.5)[0]
    result[mutation_index] = replacement
    return result


def tournament_selection(population: List[List], fitness_values: List[float],
                         tournament_size: int = 3) -> List[List]:
    """Tournament selection, including populations smaller than the tournament."""
    tournament_size = _validate_ga_integer(tournament_size, "tournament_size")
    if len(population) != len(fitness_values):
        raise ValueError("population and fitness_values must have the same length")
    n = len(population)
    selected = []
    for _ in range(n):
        candidates = random.sample(range(n), min(tournament_size, n))
        best_idx = max(candidates, key=lambda i: fitness_values[i])
        selected.append(population[best_idx].copy())
    return selected


# ---------- 改进8：精英保留 ----------
def elite_preservation(population: List[List], fitness_values: List[float],
                       elite_ratio: float = 0.1) -> Tuple[List[List], List[float]]:
    """Retain ceil(rho*P) elites, reusing their already evaluated fitness."""
    if not math.isfinite(elite_ratio) or not 0.0 <= elite_ratio <= 1.0:
        raise ValueError("elite_ratio must be finite and in [0,1]")
    if len(population) != len(fitness_values):
        raise ValueError("population and fitness_values must have the same length")
    elite_size = int(math.ceil(elite_ratio * len(population)))
    indices = sorted(range(len(population)), key=lambda i: fitness_values[i], reverse=True)[:elite_size]
    return ([population[i].copy() for i in indices], [fitness_values[i] for i in indices])


def improved_genetic_algorithm(hypergraph: Hypergraph, target_nodes: Set,
                               budget: int, max_generations: int = None,
                               pop_size: int = None,
                               verbose: bool = True) -> Tuple[List, Dict[str, Any]]:
    """Full GA: mixed initialization, adaptive rates, target-aware mutation."""
    return run_genetic_algorithm(hypergraph, target_nodes, budget,
                                 max_generations=max_generations, pop_size=pop_size,
                                 verbose=verbose, initializer="mixed", adaptive=True,
                                 mutation="intelligent")


# ============================== 6. 可视化功能 ==============================


def _set_figure_axes_white_background(fig: Any) -> None:
    """Figure 与所有子图 Axes 背景设为白色，并使用期刊常见的简洁坐标轴。"""
    fig.patch.set_facecolor("white")
    for ax in fig.axes:
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("#222222")
            ax.spines[side].set_linewidth(0.65)
        ax.tick_params(direction="out", length=3, width=0.6, colors="#222222")


def _apply_light_line_grid(ax: Any) -> None:
    """折线图用：只保留浅色主网格，避免网格压过数据。"""
    ax.grid(
        True,
        which="major",
        axis="both",
        color="#e6e6e6",
        linestyle="-",
        linewidth=0.45,
        alpha=0.9,
        zorder=0,
    )
    ax.set_axisbelow(True)


def _chart_title(hypergraph_stem: str, description: str) -> str:
    """组合图标题：[超图名称] - [功能描述]。"""
    stem = (hypergraph_stem or "").strip() or "dataset"
    return f"{stem} - {description}"


def _generation_axis_ticks(n_gen: int) -> np.ndarray:
    """为演化轨迹图生成期刊风格的横轴刻度（适配 200 代等较长序列）。"""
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


# ---------- 改进12：清晰的可视化（收敛曲线单独绘制） ----------
def plot_convergence_curve(
    history: Dict[str, Any],
    save_path: Optional[str] = None,
    *,
    hypergraph_stem: str = "dataset",
):
    """绘制收敛曲线（仅最优适应度 best_fitness，不绘制种群平均）。"""
    if not history['best_fitness']:
        print("警告: 没有历史数据可绘制")
        return

    _apply_publication_style()
    best_series = [float(v) for v in history['best_fitness']]
    n_gen = len(best_series)
    generations = np.arange(1, n_gen + 1, dtype=float)

    fig, ax = plt.subplots(figsize=(3.54, 2.65))
    ax.plot(
        generations,
        best_series,
        color=JOURNAL_COLOR_CYCLE[0],
        linewidth=1.35,
        solid_capstyle="round",
        label='Best fitness',
        zorder=3,
    )
    ax.set_xlabel('Generation')
    ax.set_ylabel('Fitness')
    ax.set_title(_chart_title(hypergraph_stem, "GA convergence"))
    ax.set_xlim(0.0, float(n_gen))
    ax.set_xticks(_generation_axis_ticks(n_gen))
    hi = max(best_series) if best_series else 0.0
    lo = min(best_series) if best_series else 0.0
    span = max(hi - lo, abs(hi) * 0.1, 0.01)
    ymin = min(0.0, lo - 0.08 * span) if lo <= 0 else lo * 0.9
    ymax = max(0.0, hi) + 0.08 * span
    ax.set_ylim(ymin, ymax)
    yticks = np.linspace(ymin, ymax, 6)
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(
        FormatStrFormatter(f"%.{_evolution_trajectory_yaxis_decimals(yticks)}f")
    )
    ax.legend(loc="best", handlelength=1.8)
    _set_figure_axes_white_background(fig)
    _apply_light_line_grid(ax)
    fig.tight_layout(pad=0.3)

    _save_publication_figure(fig, save_path)
    plt.close(fig)


def plot_algorithm_comparison(
    results: Dict[str, Dict],
    save_path: Optional[str] = None,
    *,
    hypergraph_stem: str = """Plot true bar heights from zero and retain negative fitness values.""",
):
    """
    绘制算法性能对比柱状图（适应度、目标覆盖率、非目标抑制率）。

    使用等间距数值横坐标与统一柱宽，避免分类轴上柱宽/位置异常；纵轴在数据全为正时
    取下限最小值减 10%、上限最大值加 10%，含零或负值时下限固定为 0、上限仍为最大值加 10%，
    柱底与纵轴下限对齐，保证柱高与数值成比例。
    数值标签的垂直偏移按当前 y 轴跨度的比例计算，避免适应度子图沿用 +0.5 固定偏移
    在小数值时与柱高不匹配、或挤压纵轴有效区间的问题。
    """
    if not results:
        print("警告: 没有结果数据可绘制")
        return

    algorithms = list(results.keys())
    n = len(algorithms)
    x = np.arange(n, dtype=float)
    bar_width = 0.62 if n <= 6 else 0.52
    fig_height = JOURNAL_PANEL_HEIGHT + (0.95 if n > 9 else 0.0)

    fitness_values = [results[algo]["fitness"] for algo in algorithms]
    coverage_values = [results[algo]["target_coverage"] for algo in algorithms]
    suppression_values = [results[algo]["nontarget_suppression"] for algo in algorithms]

    _apply_publication_style()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(JOURNAL_TWO_COLUMN_WIDTH, fig_height),
        sharey=False,
    )
    fig.suptitle(
        _chart_title(hypergraph_stem, "Algorithm performance comparison"),
        fontsize=7,
        y=0.955,
    )
    colors = [_algorithm_color(algo, i) for i, algo in enumerate(algorithms)]
    xlabels = [_algorithm_label(algo) for algo in algorithms]

    def _draw_bars_with_labels(
        ax,
        values: List[float],
        *,
        title: str,
        ylabel: str,
    ) -> None:
        vals = [float(v) for v in values]
        lo = min(vals) if vals else 0.0
        hi = max(vals) if vals else 0.0
        span = max(hi - min(0.0, lo), abs(lo), 0.01)
        ymin = min(0.0, lo) - (0.08 * span if lo < 0 else 0.0)
        ymax = max(0.0, hi) + 0.08 * span
        bar_heights = vals
        bars = ax.bar(
            x,
            bar_heights,
            bottom=0.0,
            width=bar_width,
            color=colors,
            alpha=0.92,
            align="center",
            edgecolor="#222222",
            linewidth=0.35,
            zorder=3,
        )
        for bar, algo in zip(bars, algorithms):
            if algo == "CSG-GA":
                bar.set_alpha(1.0)
                bar.set_linewidth(0.85)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        if n > 9:
            ax.set_xticklabels(xlabels, rotation=90, ha="center", va="top", fontsize=5.5)
            ax.tick_params(axis="x", pad=2.0)
        else:
            ax.set_xticklabels(
                xlabels,
                rotation=35 if n > 5 else 25,
                ha="right",
                fontsize=6.2 if n > 7 else 6.8,
            )
            ax.tick_params(axis="x", pad=1.5)
        ax.set_xlim(x.min() - 0.52, x.max() + 0.52)
        ax.grid(True, axis="y", color="#e6e6e6", linestyle="-", linewidth=0.45, alpha=0.9, zorder=0)
        ax.set_axisbelow(True)

        ax.set_ylim(ymin, ymax)
        yspan = ymax - ymin
        off = max(yspan * 0.018, hi * 0.02 if hi > 0 else 0.01)

        # Dense panels should not print every value; journal figures favor labels only
        # for the proposed method and the panel best to keep the plot readable.
        label_all = n <= 5
        best_idx = int(np.argmax(vals)) if vals else -1
        for idx, (bar, val) in enumerate(zip(bars, vals)):
            if not label_all and algorithms[idx] != "CSG-GA" and idx != best_idx:
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + (off if val >= 0 else -off),
                f"{val:.2f}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=6.2,
                fontweight="bold" if algorithms[idx] == "CSG-GA" else "normal",
                clip_on=False,
            )

        labeled_vals = [vals[i] for i in range(len(vals)) if label_all or algorithms[i] == "CSG-GA" or i == best_idx]
        top_txt = (max(labeled_vals) if labeled_vals else hi) + off
        if top_txt > ymax * 0.999:
            ax.set_ylim(ymin, max(ymax, top_txt * 1.06))

        ax.set_yticks(np.linspace(ymin, ax.get_ylim()[1], 6))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    _draw_bars_with_labels(
        axes[0], fitness_values, title="Fitness", ylabel="Fitness"
    )
    _draw_bars_with_labels(
        axes[1],
        coverage_values,
        title="Target coverage",
        ylabel="Coverage",
    )
    _draw_bars_with_labels(
        axes[2],
        suppression_values,
        title="Non-target suppression",
        ylabel="Suppression rate",
    )

    _set_figure_axes_white_background(fig)
    fig.tight_layout(
        rect=[0.02, 0.02, 0.98, 0.94],
        pad=0.25,
        w_pad=0.65,
        h_pad=0.35,
    )
    _save_publication_figure(fig, save_path)
    plt.close(fig)


def _plot_budget_lines_on_ax(
    ax: Any,
    x_values: List[float],
    results_dict: Dict[str, Dict[str, List[float]]],
    *,
    metric_key: str,
    marker: str,
    xlabel: str,
    ylabel: str,
    title: str,
    ylim: Optional[Tuple[float, float]] = None,
) -> None:
    """在指定 Axes 上绘制多预算折线（横轴留白收紧；图例由组合图统一绘制）。"""
    alg_names = list(results_dict.keys())
    n_alg = max(len(alg_names), 1)
    for idx, alg in enumerate(alg_names):
        metrics = results_dict[alg]
        yvals = metrics.get(metric_key, [])
        if len(yvals) != len(x_values):
            print(f"Warning: length mismatch for {alg} ({metric_key}), skipped.")
            continue
        ax.plot(
            x_values,
            yvals,
            marker=_algorithm_marker(alg, idx) if len(alg_names) > 1 else marker,
            markersize=5.2 if alg == "CSG-GA" else 3.5,
            markeredgewidth=0.6,
            markeredgecolor="white" if alg == "CSG-GA" else _algorithm_color(alg, idx),
            linewidth=2.1 if alg == "CSG-GA" else 1.05,
            linestyle=_algorithm_linestyle(alg, idx),
            label=_algorithm_label(alg),
            color=_algorithm_color(alg, idx),
            alpha=1.0 if alg == "CSG-GA" else 0.78,
            clip_on=False,
            zorder=5 if alg == "CSG-GA" else 3,
        )
    xmin, xmax = float(min(x_values)), float(max(x_values))
    span = xmax - xmin if xmax > xmin else 1.0
    # 减小左右留白（原单图 max(2.0, span*0.06) 在横轴为 2~10 时过宽）
    x_pad = max(0.35, span * 0.018)
    ax.set_xlim(xmin - x_pad, xmax + x_pad)
    ax.set_xticks(list(x_values))
    if ylim is not None:
        ax.set_ylim(float(ylim[0]), float(ylim[1]))
        ax.set_yticks(np.linspace(float(ylim[0]), float(ylim[1]), 6))
    else:
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _apply_light_line_grid(ax)


def plot_multi_budget_metrics_panel(
    x_values: List[float],
    results_dict: Dict[str, Dict[str, List[float]]],
    *,
    xlabel: str = "Seed budget (% of |V|)",
    ylim_coverage: Optional[Tuple[float, float]] = None,
    ylim_non_target_ratio: Optional[Tuple[float, float]] = None,
    ylim_total_spread: Optional[Tuple[float, float]] = None,
    hypergraph_stem: str = "dataset",
    save_path: Optional[str] = None,
) -> None:
    """
    多预算扫描三张折线图合并为一张图的一行三列子图（布局类似算法对比柱状图），
    横轴左右留白已收紧，整体更接近横向排布的方形观感。
    """
    _apply_publication_style()
    if not x_values or not results_dict:
        print("Warning: no data to plot for multi-budget panel.")
        return

    n_series = len(results_dict)
    fig_height = JOURNAL_PANEL_HEIGHT + (0.42 if n_series > 9 else 0.0)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(JOURNAL_TWO_COLUMN_WIDTH, fig_height),
        sharey=False,
    )

    _plot_budget_lines_on_ax(
        axes[0],
        x_values,
        results_dict,
        metric_key="coverage",
        marker="o",
        xlabel=xlabel,
        ylabel="Target coverage",
        title="Target coverage",
        ylim=ylim_coverage,
    )
    _plot_budget_lines_on_ax(
        axes[1],
        x_values,
        results_dict,
        metric_key="non_target_ratio",
        marker="s",
        xlabel=xlabel,
        ylabel="Non-target activation ratio",
        title="Non-target side effect",
        ylim=ylim_non_target_ratio,
    )
    _plot_budget_lines_on_ax(
        axes[2],
        x_values,
        results_dict,
        metric_key="total_spread",
        marker="^",
        xlabel=xlabel,
        ylabel="Total spread",
        title="Propagation scale",
        ylim=ylim_total_spread,
    )

    fig.suptitle(_chart_title(hypergraph_stem, "Budget sensitivity"), fontsize=7, y=0.955)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        if len(labels) > 9:
            ncol = 4
            legend_y = 0.012
            layout_bottom = 0.24
        else:
            ncol = min(9, max(1, len(labels)))
            legend_y = 0.075
            layout_bottom = 0.145
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, legend_y),
            ncol=ncol,
            fontsize=6.2,
            handlelength=1.35,
            handletextpad=0.35,
            columnspacing=0.55,
            labelspacing=0.2,
        )
    else:
        layout_bottom = 0.145

    _set_figure_axes_white_background(fig)
    fig.tight_layout(rect=[0.02, layout_bottom, 0.98, 0.94], pad=0.25, w_pad=0.7)
    _save_publication_figure(fig, save_path, pad_inches=0.04)
    plt.close(fig)


def _new_activated_ratio(seeds: List, target_influence: float, target_nodes: Set) -> float:
    """新激活节点比例 = 目标覆盖率 - |seeds ∩ T| / |T|。"""
    total_target = len(target_nodes)
    if total_target <= 0:
        return 0.0
    seed_target = sum(1 for node_id in set(seeds) if node_id in target_nodes)
    return (float(target_influence) - seed_target) / total_target


def _aggregate_improved_ga_run_results(
    run_results, hypergraph, target_nodes, budget, base_seed, *, repeats=30,
    algorithm_name="CSG-GA",
):
    """Aggregate only a complete, validated repeat group; failures abort the group."""
    run_results = require_successful_runs(
        run_results, repeats, algorithm_name,
        numeric_fields=("fitness", "coverage", "suppression", "time",
                        "target_influence", "nontarget_influence", "total_spread"),
        require_history=True, expected_budget=budget, allowed_nodes=hypergraph.nodes,
    )
    fitnesses = [float(r["fitness"]) for r in run_results]
    histories = [r["history"] for r in run_results]
    seeds_per_run = [list(r["seeds"]) for r in run_results]
    best_idx = int(np.argmax(fitnesses))
    target_n, non_target_n = len(target_nodes), len(hypergraph.nodes) - len(target_nodes)
    n = len(hypergraph.nodes)
    avg_history = {}
    for field in ("best_fitness", "avg_fitness", "convergence", "pc_values", "pm_values", "generation_time"):
        if all(field in h for h in histories):
            lengths = {len(h[field]) for h in histories}
            if len(lengths) == 1:
                avg_history[field] = np.mean([h[field] for h in histories], axis=0).tolist() if next(iter(lengths)) else []
    rows = []
    for result in run_results:
        idx = int(result["index"])
        ti, nti = float(result["target_influence"]), float(result["nontarget_influence"])
        rows.append({
            "run_index": idx, "seed": base_seed + budget * 100 + idx,
            "fitness": float(result["fitness"]), "target_coverage": float(result["coverage"]),
            "nontarget_suppression": float(result["suppression"]),
            "new_activated_ratio": _new_activated_ratio(result["seeds"], ti, target_nodes),
            "target_influence": ti, "nontarget_influence": nti,
            "total_spread": (ti + nti) / n if n else 0.0,
            "non_target_ratio": nti / non_target_n if non_target_n else 0.0,
            "runtime_sec": float(result["time"]), "ok": True, "error": "",
            "seed_node_ids": json.dumps(_to_original_ids(hypergraph, result["seeds"]), ensure_ascii=False),
        })
    mean = lambda key: float(np.mean([row[key] for row in rows]))
    return {
        "seeds": seeds_per_run[best_idx].copy(), "fitness": mean("fitness"),
        "target_coverage": mean("target_coverage"), "nontarget_suppression": mean("nontarget_suppression"),
        "new_activated_ratio": mean("new_activated_ratio"),
        "time": mean("runtime_sec"), "history": avg_history,
        "target_influence": mean("target_influence"), "nontarget_influence": mean("nontarget_influence"),
        "total_spread": mean("total_spread"), "non_target_ratio": mean("non_target_ratio"),
        "std_fitness": float(np.std(fitnesses)), "repeat_runs": rows,
        "histories": histories, "seeds_per_run": seeds_per_run,
        "num_repeats": len(rows), "num_success": len(rows), "num_failed": 0,
        "seed_selection": "best_of_repeats",
        "algorithm_parameters": dict(histories[0].get("ga_config", {})),
    }


def run_improved_ga_with_repeats(
    hypergraph: Hypergraph,
    target_nodes: Set,
    budget: int,
    *,
    verbose_ga: bool = False,
    base_seed: int = 42,
    repeats: int = 30,
) -> Dict[str, Any]:
    """独立运行CSG-GA repeats 次，返回完整聚合结果（含 repeat_runs、histories）。"""
    _validate_seed_budget(hypergraph, budget)
    if not target_nodes:
        raise ValueError("target_nodes must not be empty")

    task_args = [
        (run_idx, hypergraph, target_nodes, budget, verbose_ga, base_seed + budget * 100 + run_idx)
        for run_idx in range(repeats)
    ]
    run_results = _run_parallel_tasks(
        _run_improved_ga_repeat_worker,
        task_args,
        f"CSG-GA(k={budget})",
    )
    run_results = sorted(run_results, key=lambda item: int(item.get("index", 0)))

    bundle = _aggregate_improved_ga_run_results(
        run_results, hypergraph, target_nodes, budget, base_seed, repeats=repeats
    )

    if verbose_ga:
        for row in bundle.get("repeat_runs", []):
            if row.get("ok"):
                print(
                    f"    GA run {int(row['run_index']) + 1}: fitness={row['fitness']:.4f}, "
                    f"coverage={row['target_coverage']:.4f}, "
                    f"suppression={row['nontarget_suppression']:.4f}, "
                    f"spread={row['total_spread']:.4f}"
                )

    return bundle


def run_original_ga_with_repeats(
    hypergraph: Hypergraph,
    target_nodes: Set,
    budget: int,
    *,
    verbose_ga: bool = False,
    base_seed: int = 42,
    repeats: int = 30,
) -> Dict[str, Any]:
    """独立运行原始 GA repeats 次。种子与聚合方式和同预算下的 CSG-GA 一致。"""
    _validate_seed_budget(hypergraph, budget)
    if not target_nodes:
        raise ValueError("target_nodes must not be empty")

    task_args = [
        (run_idx, hypergraph, target_nodes, budget, verbose_ga, base_seed + budget * 100 + run_idx)
        for run_idx in range(repeats)
    ]
    run_results = _run_parallel_tasks(
        _run_original_ga_repeat_worker,
        task_args,
        f"GA(k={budget})",
    )
    run_results = sorted(run_results, key=lambda item: int(item.get("index", 0)))
    return _aggregate_improved_ga_run_results(
        run_results, hypergraph, target_nodes, budget, base_seed,
        repeats=repeats, algorithm_name="GA",
    )


def run_improved_ga_and_metrics(
    hypergraph: Hypergraph,
    target_nodes: Set,
    budget: int,
    *,
    verbose_ga: bool = False,
    base_seed: int = 42,
) -> Tuple[float, float, float, float]:
    """
    独立运行CSG-GA 30 次，返回各指标均值（适应度、覆盖率、抑制率、总传播比例）。
    """
    if budget <= 0 or not target_nodes:
        return 0.0, 0.0, 0.0, 0.0

    bundle = run_improved_ga_with_repeats(
        hypergraph, target_nodes, budget, verbose_ga=verbose_ga, base_seed=base_seed
    )
    return (
        float(bundle.get("fitness", 0.0)),
        float(bundle.get("target_coverage", 0.0)),
        float(bundle.get("nontarget_suppression", 0.0)),
        float(bundle.get("total_spread", 0.0)),
    )


# ============================== 7. 主函数和实验框架 ==============================


def default_baseline_result():
    """返回一个空的基线结果字典"""
    return {
        'seeds': [],
        'fitness': 0.0,
        'target_coverage': 0.0,
        'nontarget_suppression': 0.0,
        'time': 0.0,
        'target_influence': 0,
        'nontarget_influence': 0,
    }


def build_result(seeds, fitness, final_target, final_nontarget, target_nodes, hypergraph, running_time):
    """构建标准结果字典"""
    target_coverage = final_target / len(target_nodes) if target_nodes else 0
    if target_nodes and len(hypergraph.nodes) > len(target_nodes):
        nontarget_suppression = 1 - final_nontarget / (len(hypergraph.nodes) - len(target_nodes))
    else:
        nontarget_suppression = 0.0
    return {
        'seeds': seeds,
        'fitness': fitness,
        'target_coverage': target_coverage,
        'nontarget_suppression': nontarget_suppression,
        'time': running_time,
        'target_influence': final_target,
        'nontarget_influence': final_nontarget,
    }


def run_baseline_with_repeats(
    func, hypergraph, target_nodes, budget, repeats=30, *, base_seed=42,
    repeat_seed_salt=0, **kwargs
):
    """All requested repeats must succeed. Failures are diagnosed, never zero-filled."""
    _validate_seed_budget(hypergraph, budget)
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    n, nt = len(hypergraph.nodes), len(hypergraph.nodes) - len(target_nodes)
    stochastic = func in (run_baseline_random, run_baseline_pso, run_baseline_hyperim_ss_t)
    offset = 0 if func is run_baseline_random else budget * 100
    expected = repeats if stochastic else 1
    if stochastic:
        args = []
        for i in range(repeats):
            repeat_seed = base_seed + offset + i + repeat_seed_salt
            call_kwargs = dict(kwargs)
            # HyperIM-SS-T 使用显式随机种子，不能只依赖全局 RNG。
            if func is run_baseline_hyperim_ss_t:
                call_kwargs["seed"] = repeat_seed
            args.append((i, func.__name__, hypergraph, target_nodes, budget, call_kwargs, repeat_seed))
        raw = _run_parallel_tasks(_run_baseline_repeat_worker, args, "{}(k={})".format(func.__name__, budget))
    else:
        try:
            result = dict(func(hypergraph, target_nodes, budget, **kwargs))
            result.setdefault("ok", True)
            result["index"] = 0
        except Exception as exc:
            import traceback
            result = {"index": 0, "ok": False, "error": "{}: {}".format(type(exc).__name__, exc),
                      "traceback": traceback.format_exc()}
        raw = [result]
    results = require_successful_runs(
        raw, expected, func.__name__, numeric_fields=("fitness", "target_coverage", "nontarget_suppression",
                                                    "target_influence", "nontarget_influence", "time"),
        expected_budget=budget, allowed_nodes=hypergraph.nodes)
    rows, seeds_per_run = [], []
    for result in results:
        idx = int(result["index"])
        seeds = list(result["seeds"])
        seeds_per_run.append(seeds)
        ti, nti = float(result["target_influence"]), float(result["nontarget_influence"])
        surrogate = result.get("surrogate_score", None)
        rows.append({
            "run_index": idx, "seed": base_seed + offset + idx + repeat_seed_salt,
            "fitness": float(result["fitness"]), "target_coverage": float(result["target_coverage"]),
            "nontarget_suppression": float(result["nontarget_suppression"]),
            "new_activated_ratio": _new_activated_ratio(seeds, ti, target_nodes),
            "target_influence": ti, "nontarget_influence": nti,
            "total_spread": (ti + nti) / n, "non_target_ratio": nti / nt if nt else 0.0,
            "runtime_sec": float(result["time"]), "ok": True, "error": "",
            "seed_node_ids": json.dumps(_to_original_ids(hypergraph, seeds), ensure_ascii=False),
            "surrogate_score": "" if surrogate is None else float(surrogate),
        })
    fitnesses = [r["fitness"] for r in rows]
    mean = lambda key: float(np.mean([r[key] for r in rows]))
    return {
        "seeds": seeds_per_run[int(np.argmax(fitnesses))].copy(),
        "fitness": mean("fitness"), "target_coverage": mean("target_coverage"),
        "nontarget_suppression": mean("nontarget_suppression"),
        "new_activated_ratio": mean("new_activated_ratio"),
        "target_influence": mean("target_influence"), "nontarget_influence": mean("nontarget_influence"),
        "total_spread": mean("total_spread"), "non_target_ratio": mean("non_target_ratio"),
        "time": mean("runtime_sec"), "std_fitness": float(np.std(fitnesses)),
        "repeat_runs": rows, "seeds_per_run": seeds_per_run, "num_repeats": len(rows),
        "num_success": len(rows), "num_failed": 0,
        "seed_selection": "best_of_repeats" if stochastic else "single_run",
        "algorithm_parameters": dict(kwargs),
    }


def run_baseline_random(hypergraph: Hypergraph, target_nodes: Set,
                        budget: int, n_trials: int = 1) -> Dict[str, float]:
    """随机选择基线算法"""
    print("运行随机选择基线算法...")

    start_time = time.time()
    best_fitness = float("-inf")
    best_seeds = []
    best_target = 0
    best_nontarget = 0

    for _ in range(n_trials):
        # 固定随机排列并取其前缀，使同一次预算扫描中较大预算包含较小预算的种子集
        all_nodes_list = sorted(
            hypergraph.all_node_ids, key=lambda node_id: (str(type(node_id)), str(node_id))
        )
        if budget <= 0 or not all_nodes_list:
            seeds = []
        else:
            random.shuffle(all_nodes_list)
            seeds = all_nodes_list[:min(budget, len(all_nodes_list))]

        target_influence, nontarget_influence = evaluate_influence(
            hypergraph, seeds, target_nodes
        )
        fitness = compute_fitness(
            target_influence,
            nontarget_influence,
            len(target_nodes),
            len(hypergraph.nodes) - len(target_nodes),
            lam=1.0,
        )

        if fitness > best_fitness:
            best_fitness = fitness
            best_seeds = seeds
            best_target = target_influence
            best_nontarget = nontarget_influence

    running_time = time.time() - start_time

    return {
        'seeds': best_seeds,
        'fitness': best_fitness,
        'target_coverage': best_target / len(target_nodes) if target_nodes else 0,
        'nontarget_suppression': 1 - best_nontarget / (
                    len(hypergraph.nodes) - len(target_nodes)) if target_nodes and len(hypergraph.nodes) > len(
            target_nodes) else 0,
        'time': running_time,
        'target_influence': best_target,
        'nontarget_influence': best_nontarget,
    }


def run_baseline_degree(hypergraph: Hypergraph, target_nodes: Set,
                        budget: int) -> Dict[str, float]:
    """基于度的启发式算法"""
    print("运行度中心性基线算法...")

    start_time = time.time()

    # 从全图所有节点中按超度降序选择前 budget 个节点
    node_degrees = []
    for node_id, node in hypergraph.nodes.items():
        node_degrees.append((node_id, node.Degree))
    node_degrees.sort(key=lambda x: x[1], reverse=True)
    seeds = [node_id for node_id, _ in node_degrees[: max(0, budget)]]

    target_influence, nontarget_influence = evaluate_influence(
        hypergraph, seeds, target_nodes
    )
    fitness = compute_fitness(
        target_influence,
        nontarget_influence,
        len(target_nodes),
        len(hypergraph.nodes) - len(target_nodes),
        lam=1.0,
    )

    running_time = time.time() - start_time



    return {
        'seeds': seeds,
        'fitness': fitness,
        'target_coverage': target_influence / len(target_nodes) if target_nodes else 0,
        'nontarget_suppression': 1 - nontarget_influence / (
                    len(hypergraph.nodes) - len(target_nodes)) if target_nodes and len(hypergraph.nodes) > len(
            target_nodes) else 0,
        'time': running_time,
        'target_influence': target_influence,
        'nontarget_influence': nontarget_influence,
    }


def run_baseline_pagerank(hypergraph: Hypergraph, target_nodes: Set, budget: int) -> Dict[str, float]:
    """基于超图PageRank的基线算法（使用networkx投影图计算PageRank）"""
    print("运行PageRank基线算法...")
    start_time = time.time()

    # 构建投影图
    G = nx.Graph()
    for edge in hypergraph.edges.values():
        nodes = edge.Nodeinfo_id
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                G.add_edge(nodes[i], nodes[j])

    # 计算PageRank
    pr = nx.pagerank(G, alpha=0.85)

    # 从全图所有节点中按PageRank值降序选择前 budget 个节点
    all_pr = [(node, pr.get(node, 0)) for node in hypergraph.all_node_ids]
    sorted_nodes = sorted(all_pr, key=lambda x: x[1], reverse=True)
    seeds = [node for node, _ in sorted_nodes[: max(0, budget)]]

    # 评估
    target_influence, nontarget_influence = evaluate_influence(hypergraph, seeds, target_nodes)
    fitness = compute_fitness(
        target_influence,
        nontarget_influence,
        len(target_nodes),
        len(hypergraph.nodes) - len(target_nodes),
        lam=1.0,
    )
    running_time = time.time() - start_time

    return {
        'seeds': seeds,
        'fitness': fitness,
        'target_coverage': target_influence / len(target_nodes) if target_nodes else 0,
        'nontarget_suppression': 1 - nontarget_influence / (
                    len(hypergraph.nodes) - len(target_nodes)) if target_nodes and len(hypergraph.nodes) > len(
            target_nodes) else 0,
        'time': running_time,
        'target_influence': target_influence,
        'nontarget_influence': nontarget_influence,
    }


def _run_adaptive_centrality(
    hypergraph: Hypergraph,
    target_nodes: Set,
    budget: int,
    centrality: str,
) -> Dict[str, float]:
    """按“选择—阈值扩散—更新剩余非激活节点分数”执行自适应中心性基线。"""
    start_time = time.time()

    if budget <= 0 or not hypergraph.all_node_ids:
        return default_baseline_result()

    budget = _validate_seed_budget(hypergraph, budget)
    selected: List = []
    inactive_nodes = set(hypergraph.all_node_ids)
    inactive_edges = set(hypergraph.edges.keys())

    for _ in range(min(budget, len(hypergraph.all_node_ids))):
        if not inactive_nodes:
            # Full activation cannot change under additional seeds. Complete
            # the requested cardinality deterministically for fair reporting.
            remaining = sorted(set(hypergraph.all_node_ids) - set(selected))
            selected.extend(remaining[:budget - len(selected)])
            break

        if centrality == "HD":
            scores = {
                node_id: sum(
                    1 for edge_id in hypergraph.nodes[node_id].Edgeinfo_id
                    if edge_id in inactive_edges
                )
                for node_id in inactive_nodes
            }
        elif centrality == "NC":
            scores = {}
            for node_id in inactive_nodes:
                neighbors = set()
                for edge_id in hypergraph.nodes[node_id].Edgeinfo_id:
                    if edge_id in inactive_edges:
                        neighbors.update(
                            nid for nid in hypergraph.edges[edge_id].Nodeinfo_id
                            if nid != node_id and nid in inactive_nodes
                        )
                scores[node_id] = len(neighbors)
        elif centrality == "PR":
            projection = nx.Graph()
            projection.add_nodes_from(inactive_nodes)
            for edge_id in inactive_edges:
                residual_nodes = [
                    nid for nid in hypergraph.edges[edge_id].Nodeinfo_id
                    if nid in inactive_nodes
                ]
                for i in range(len(residual_nodes)):
                    for j in range(i + 1, len(residual_nodes)):
                        projection.add_edge(residual_nodes[i], residual_nodes[j])
            scores = nx.pagerank(projection, alpha=0.85)
        else:
            raise ValueError(f"未知自适应中心性类型: {centrality}")

        best_node = max(inactive_nodes, key=lambda n: (scores.get(n, 0.0), str(n)))
        selected.append(best_node)
        _, activated_nodes, activated_edges = activation_rule(hypergraph, selected)
        inactive_nodes.difference_update(activated_nodes)
        inactive_edges.difference_update(activated_edges)

    final_target, final_nontarget = evaluate_influence(hypergraph, selected, target_nodes)
    fitness = compute_fitness(
        final_target,
        final_nontarget,
        len(target_nodes),
        len(hypergraph.nodes) - len(target_nodes),
        lam=1.0,
    )
    running_time = time.time() - start_time
    return build_result(
        selected, fitness, final_target, final_nontarget,
        target_nodes, hypergraph, running_time
    )


def run_baseline_adaptive_degree(
    hypergraph: Hypergraph, target_nodes: Set, budget: int
) -> Dict[str, float]:
    """自适应超度（AHD）基线。"""
    print("运行自适应超度基线算法...")
    return _run_adaptive_centrality(hypergraph, target_nodes, budget, "HD")


def run_adaptive_neighbor_priority(
    hypergraph: Hypergraph, target_nodes: Set, budget: int
) -> Dict[str, float]:
    """自适应邻居数（ANC）基线。"""
    print("运行自适应邻居数基线算法...")
    return _run_adaptive_centrality(hypergraph, target_nodes, budget, "NC")


def run_baseline_adaptive_pagerank(
    hypergraph: Hypergraph, target_nodes: Set, budget: int
) -> Dict[str, float]:
    """自适应 PageRank（APR）基线。"""
    print("运行自适应 PageRank 基线算法...")
    return _run_adaptive_centrality(hypergraph, target_nodes, budget, "PR")


def run_neighbor_priority(hypergraph: Hypergraph, target_nodes: Set, budget: int) -> Dict[str, float]:
    """
    邻居优先算法（静态）：选择目标邻居数最多的 k 个目标节点。
    目标邻居数：节点在目标集内的邻居数量（通过共享超边连接）。
    """
    print("运行邻居优先基线算法...")
    start_time = time.time()

    if not target_nodes or budget <= 0:
        return default_baseline_result()

    # 预计算每个节点的全图邻居数
    node_neighbor_count = {}
    for node_id, node in hypergraph.nodes.items():
        neighbor_set = set()
        for edge_id in node.Edgeinfo_id:
            edge = hypergraph.edges[edge_id]
            for nid in edge.Nodeinfo_id:
                if nid != node_id:
                    neighbor_set.add(nid)
        node_neighbor_count[node_id] = len(neighbor_set)

    # 按全图邻居数降序选择前 budget 个节点
    sorted_nodes = sorted(node_neighbor_count.items(), key=lambda x: x[1], reverse=True)
    seeds = [node_id for node_id, _ in sorted_nodes[: max(0, budget)]]

    # 评估
    target_influence, nontarget_influence = evaluate_influence(hypergraph, seeds, target_nodes)
    fitness = compute_fitness(
        target_influence,
        nontarget_influence,
        len(target_nodes),
        len(hypergraph.nodes) - len(target_nodes),
        lam=1.0,
    )
    running_time = time.time() - start_time

    return build_result(seeds, fitness, target_influence, nontarget_influence, target_nodes, hypergraph, running_time)


def run_baseline_pso(hypergraph: Hypergraph, target_nodes: Set, budget: int,
                     pop_size: int = PSO_POP_SIZE, max_iter: int = PSO_MAX_ITERATIONS,
                     w: float = 0.8, c1: float = 2.0, c2: float = 2.0) -> Dict[str, float]:
    """
    基于离散粒子群优化（PSO）的种子选择基线算法。
    使用与主算法相同的传播模型（activation_rule）和适应度函数（compute_fitness）。
    每个粒子表示一个大小为 budget 的无重复种子集合。
    """
    print("运行 PSO 基线算法...")
    start_time = time.time()

    if budget <= 0 or not hypergraph.all_node_ids:
        return default_baseline_result()

    budget = _validate_seed_budget(hypergraph, budget)
    pop_size = _validate_ga_integer(pop_size, "pop_size")
    max_iter = _validate_ga_integer(max_iter, "max_iter", 0)
    if not math.isfinite(w) or not 0.0 <= w <= 1.0:
        raise ValueError("w must be finite and in [0,1]")
    for name, value in (("c1", c1), ("c2", c2)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if not set(target_nodes).issubset(hypergraph.nodes):
        raise ValueError("target_nodes contains nodes outside the hypergraph")

    all_nodes = list(hypergraph.all_node_ids)
    target_set = set(target_nodes)
    total_target = len(target_set)
    total_nontarget = len(hypergraph.nodes) - total_target
    effective_budget = min(budget, len(all_nodes))
    if effective_budget <= 0:
        return default_baseline_result()

    # ---------- 辅助函数 ----------
    def random_seed_set() -> List:
        """随机生成一个大小为 effective_budget 的无重复种子集合"""
        return random.sample(all_nodes, effective_budget)

    def evaluate(seeds: List) -> float:
        """使用主算法的传播模型和适应度函数评估种子集"""
        seeds_sorted = sorted(seeds)
        target_influence, nontarget_influence = evaluate_influence(
            hypergraph, seeds_sorted, target_nodes
        )
        return compute_fitness(
            target_influence, nontarget_influence,
            total_target, total_nontarget,
            lam=1.0
        )

    # ---------- 粒子表示与操作 ----------
    def stage_next_replacement(swap, x_set, pbest, gbest):
        """给下一轮准备一条仍然可执行的替换，供惯性项按 w 决定是否保留。

        替换尚未执行时原样保留。替换已经执行、加入节点已在集合中时，
        再向提供该节点的引导集合（个体最优或全局最优）走一步。
        """
        node_to_remove, node_to_add = swap
        if node_to_remove in x_set and node_to_add not in x_set:
            return (node_to_remove, node_to_add)
        if node_to_add not in x_set:
            removable = list(x_set)
            if not removable:
                return None
            return (random.choice(removable), node_to_add)

        guides = []
        pbest_set = set(pbest)
        gbest_set = set(gbest)
        if node_to_add in pbest_set:
            guides.append(pbest_set)
        if node_to_add in gbest_set and gbest_set != pbest_set:
            guides.append(gbest_set)
        for guide in guides:
            candidates = list(guide - x_set)
            removals = list(x_set - guide)
            if candidates and removals:
                return (random.choice(removals), random.choice(candidates))
        return None

    def update_velocity(v: List, x: List, pbest: List, gbest: List):
        """
        集合型离散速度：速度保存“移除节点、加入节点”的交换操作。
        v 只含上一轮尚未执行的替换。这些替换在本轮仍满足
        “删除节点在集合内、加入节点在集合外”时，以概率 w 保留。
        认知项和社会项仍各按原概率生成一条替换，并在本轮执行。
        执行后的学习替换再准备一条尚未执行的后续替换，留给下一轮惯性项；
        w = 0 时不准备后续替换，学习步骤与原先一致。
        返回 (本轮执行的替换, 留给下一轮的未执行替换)。
        """
        x_set = set(x)
        kept = []

        for node_to_remove, node_to_add in v:
            if (
                node_to_remove in x_set
                and node_to_add not in x_set
                and random.random() < w
            ):
                kept.append((node_to_remove, node_to_add))

        fresh = []
        cognitive_candidates = list(set(pbest) - x_set)
        cognitive_removals = list(x_set - set(pbest))
        cognitive_probability = c1 / (1.0 + c1) if c1 > 0 else 0.0
        if (
            cognitive_candidates
            and cognitive_removals
            and random.random() < cognitive_probability
        ):
            fresh.append((
                random.choice(cognitive_removals),
                random.choice(cognitive_candidates),
            ))

        social_candidates = list(set(gbest) - x_set)
        social_removals = list(x_set - set(gbest))
        social_probability = c2 / (1.0 + c2) if c2 > 0 else 0.0
        if social_candidates and social_removals and random.random() < social_probability:
            fresh.append((
                random.choice(social_removals),
                random.choice(social_candidates),
            ))

        applied = list(dict.fromkeys(kept + fresh))
        # 后续替换按“本轮执行之后”的集合来生成，本轮不执行，下一轮才能被 w 抽到。
        pending = []
        if w > 0 and fresh:
            predicted = set(update_position(x, applied))
            for swap in fresh:
                staged = stage_next_replacement(swap, predicted, pbest, gbest)
                if staged is not None:
                    pending.append(staged)
            pending = list(dict.fromkeys(pending))
        return applied, pending

    def update_position(x: List, v: List) -> List:
        """执行离散交换操作，同时保持种子数量不变且节点不重复。"""
        new_x = x.copy()
        for node_to_remove, node_to_add in v:
            if node_to_remove not in new_x or node_to_add in new_x:
                continue
            replace_idx = new_x.index(node_to_remove)
            new_x[replace_idx] = node_to_add
        return new_x

    # ---------- 初始化 ----------
    swarm = [random_seed_set() for _ in range(pop_size)]
    vel = [[] for _ in range(pop_size)]

    pbest = [p.copy() for p in swarm]
    pbest_score = [evaluate(p) for p in pbest]

    best_idx = int(np.argmax(pbest_score))
    gbest = pbest[best_idx].copy()
    gbest_score = pbest_score[best_idx]

    # ---------- 主循环 ----------
    for _ in range(max_iter):
        for i in range(pop_size):
            applied, pending = update_velocity(vel[i], swarm[i], pbest[i], gbest)
            vel[i] = pending
            swarm[i] = update_position(swarm[i], applied)

            score = evaluate(swarm[i])
            if score > pbest_score[i]:
                pbest[i] = swarm[i].copy()
                pbest_score[i] = score
                if score > gbest_score:
                    gbest = pbest[i].copy()
                    gbest_score = score

    # ---------- 最终评估 ----------
    final_target, final_nontarget = evaluate_influence(hypergraph, gbest, target_nodes)
    fitness = compute_fitness(
        final_target, final_nontarget,
        total_target, total_nontarget,
        lam=1.0
    )
    running_time = time.time() - start_time

    return build_result(gbest, fitness, final_target, final_nontarget,
                        target_nodes, hypergraph, running_time)


_TARGETED_BASELINE_API = None


def _resolve_targeted_baseline_dir() -> str:
    """Find a complete baseline bundle beside this script or a project ancestor."""
    from pathlib import Path
    required = ('baseline_common.py', 'hedv_targeted.py', 'hyperim_targeted.py', 'tci_projection.py')
    explicit = os.environ.get("HG_IM_BASELINE_DIR", "").strip().strip('"').strip("'")
    if explicit:
        path = Path(explicit).expanduser().resolve()
        missing = [name for name in required if not (path / name).is_file()]
        if missing:
            raise FileNotFoundError("HG_IM_BASELINE_DIR is incomplete: %s; missing %s" % (path, ', '.join(missing)))
        return str(path)
    checked = []
    for parent in Path(__file__).resolve().parents:
        for path in (parent / 'targeted_hyperim_baselines',
                     parent / 'targeted_hyperim_baselines' / 'targeted_hyperim_baselines'):
            checked.append(str(path))
            if all((path / name).is_file() for name in required):
                return str(path)
        if (parent / 'targeted_hyperim_baselines').is_dir():
            break  # Found the project boundary; do not use another project's files.
    raise FileNotFoundError("Complete targeted baseline bundle not found. Checked: " + '; '.join(checked))


def _load_targeted_baseline_api():
    """Load private modules bound to this evaluator, without replacing global imports."""
    global _TARGETED_BASELINE_API
    if _TARGETED_BASELINE_API is not None:
        return _TARGETED_BASELINE_API
    import importlib
    import types
    this = sys.modules[__name__]
    baseline_dir = _resolve_targeted_baseline_dir()
    identity = (os.path.abspath(__file__) + ':' + __name__).encode('utf-8')
    package_name = '_csg_baselines_' + hashlib.sha256(identity).hexdigest()[:20]
    package = types.ModuleType(package_name)
    package.__path__ = [baseline_dir]
    package.__package__ = package_name
    sys.modules[package_name] = package
    sys.modules[package_name + '.HyperGraph_IM_ImprovedGA'] = this
    try:
        common = importlib.import_module(package_name + '.baseline_common')
        if common.core is not this:
            raise RuntimeError('Baseline evaluator is not bound to the active experiment')
        api = tuple(getattr(importlib.import_module(package_name + '.' + module), function)
                    for module, function in (
                        ('hedv_targeted', 'run_hedv_targeted'),
                        ('hyperim_targeted', 'run_hyperim_targeted'),
                        ('tci_projection', 'run_tci_projection')))
    except Exception:
        for name in list(sys.modules):
            if name == package_name or name.startswith(package_name + '.'):
                sys.modules.pop(name, None)
        raise
    _TARGETED_BASELINE_API = api
    return api


def _targeted_baseline_result(raw: Dict[str, Any]) -> Dict[str, Any]:
    """保留统一评价指标，并单独带出选种代理分数。"""
    surrogate = raw.get("surrogate_score", None)
    return {
        "seeds": list(raw["seeds"]),
        "fitness": float(raw["fitness"]),
        "target_coverage": float(raw["target_coverage"]),
        "nontarget_suppression": float(raw["nontarget_suppression"]),
        "time": float(raw["time"]),
        "target_influence": int(raw["target_influence"]),
        "nontarget_influence": int(raw["nontarget_influence"]),
        "total_spread": float(raw["total_spread"]),
        "non_target_ratio": float(raw["non_target_ratio"]),
        "surrogate_score": None if surrogate is None else float(surrogate),
    }


def run_baseline_hedv_greedy_t(
    hypergraph: Hypergraph,
    target_nodes: Set,
    budget: int,
    beta: float = HEDV_BETA,
    lam: float = TARGETED_BASELINE_LAMBDA,
) -> Dict[str, Any]:
    """HEDV-Greedy-T：一跳期望贪心，最终分数为本实验的双阈值适应度。"""
    print("运行 HEDV-Greedy-T 基线算法...")
    run_hedv, _, _ = _load_targeted_baseline_api()
    raw = run_hedv(hypergraph, target_nodes, budget, beta=beta, lam=lam)
    return _targeted_baseline_result(raw)


def run_baseline_hyperim_ss_t(
    hypergraph: Hypergraph,
    target_nodes: Set,
    budget: int,
    rr_per_group: int = HYPERIM_RR_PER_GROUP,
    seed: int = 42,
    lam: float = TARGETED_BASELINE_LAMBDA,
    probability_mode: str = HYPERIM_PROBABILITY_MODE,
) -> Dict[str, Any]:
    """HyperIM-SS-T：分层 RR 采样选种。seed 由重复实验逐次注入。"""
    print("运行 HyperIM-SS-T 基线算法...")
    _, run_hyperim, _ = _load_targeted_baseline_api()
    raw = run_hyperim(
        hypergraph,
        target_nodes,
        budget,
        rr_per_group=rr_per_group,
        seed=int(seed),
        lam=lam,
        probability_mode=probability_mode,
    )
    return _targeted_baseline_result(raw)


def run_baseline_tci_projection(
    hypergraph: Hypergraph,
    target_nodes: Set,
    budget: int,
    L: int = TCI_L,
    ell: int = TCI_ELL,
    lam: float = TARGETED_BASELINE_LAMBDA,
    candidate_policy: str = TCI_CANDIDATE_POLICY,
) -> Dict[str, Any]:
    """TCI-Projection：2-section 投影上的静态集体影响，候选范围为全图。"""
    print("运行 TCI-Projection 基线算法...")
    _, _, run_tci = _load_targeted_baseline_api()
    raw = run_tci(
        hypergraph,
        target_nodes,
        budget,
        L=L,
        ell=ell,
        lam=lam,
        candidate_policy=candidate_policy,
    )
    return _targeted_baseline_result(raw)


def run_comparative_experiment(hypergraph: Hypergraph, target_nodes: Set,
                               budget: int = 10) -> Dict[str, Dict]:
    """运行对比实验（CSG-GA、GA、RA、PSO、HyperIM-SS-T 各独立运行 30 次取均值）。"""
    results: Dict[str, Dict] = {}

    if budget <= 0:
        print("错误: 预算为0，无法运行实验")
        return results

    repeats = 30
    base_seed = 42

    def _isolate_rng_for(algorithm_key: str) -> None:
        """与多预算扫描一致：每个算法单独一条种子，避免全局 RNG 串联。"""
        off = _baseline_seed_offset(algorithm_key)
        s = 42 + int(budget) + off
        random.seed(s)
        np.random.seed(s)

    # 1. 随机算法（RA，30 次独立运行取均值）
    _isolate_rng_for("RA")
    results['RA'] = run_baseline_with_repeats(
        run_baseline_random, hypergraph, target_nodes, budget,
        repeats=repeats, base_seed=base_seed, n_trials=1,
        repeat_seed_salt=_baseline_seed_offset("RA"),
    )

    # 2. 超度（HD）
    _isolate_rng_for("HD")
    results['HD'] = run_baseline_with_repeats(
        run_baseline_degree, hypergraph, target_nodes, budget, repeats=1,
    )

    # 3. 邻居数（NC）
    _isolate_rng_for("NC")
    results['NC'] = run_baseline_with_repeats(
        run_neighbor_priority, hypergraph, target_nodes, budget, repeats=1,
    )

    # 4. PageRank（PR）
    _isolate_rng_for("PR")
    results['PR'] = run_baseline_with_repeats(
        run_baseline_pagerank, hypergraph, target_nodes, budget, repeats=1,
    )

    # 5. 自适应超度（AHD）
    _isolate_rng_for("AHD")
    results['AHD'] = run_baseline_with_repeats(
        run_baseline_adaptive_degree, hypergraph, target_nodes, budget, repeats=1,
    )

    # 6. 自适应邻居数（ANC）
    _isolate_rng_for("ANC")
    results['ANC'] = run_baseline_with_repeats(
        run_adaptive_neighbor_priority, hypergraph, target_nodes, budget, repeats=1,
    )

    # 7. 自适应 PageRank（APR）
    _isolate_rng_for("APR")
    results['APR'] = run_baseline_with_repeats(
        run_baseline_adaptive_pagerank, hypergraph, target_nodes, budget, repeats=1,
    )

    # 8. PSO 基线（30 次独立运行取均值）
    _isolate_rng_for("PSO")
    results['PSO'] = run_baseline_with_repeats(
        run_baseline_pso, hypergraph, target_nodes, budget,
        repeats=repeats, base_seed=base_seed, pop_size=PSO_POP_SIZE, max_iter=PSO_MAX_ITERATIONS,
        repeat_seed_salt=_baseline_seed_offset("PSO"),
    )

    # 9. HEDV-Greedy-T（确定性选种，只运行 1 次）
    _isolate_rng_for("HEDV-Greedy-T")
    results["HEDV-Greedy-T"] = run_baseline_with_repeats(
        run_baseline_hedv_greedy_t,
        hypergraph,
        target_nodes,
        budget,
        repeats=1,
        beta=HEDV_BETA,
        lam=TARGETED_BASELINE_LAMBDA,
    )

    # 10. HyperIM-SS-T（随机算法，与 RA/PSO/CSG-GA 一样独立运行 30 次取均值）
    _isolate_rng_for("HyperIM-SS-T")
    results["HyperIM-SS-T"] = run_baseline_with_repeats(
        run_baseline_hyperim_ss_t,
        hypergraph,
        target_nodes,
        budget,
        repeats=repeats,
        base_seed=base_seed,
        repeat_seed_salt=_baseline_seed_offset("HyperIM-SS-T"),
        rr_per_group=HYPERIM_RR_PER_GROUP,
        probability_mode=HYPERIM_PROBABILITY_MODE,
        lam=TARGETED_BASELINE_LAMBDA,
    )

    # 11. TCI-Projection（确定性选种，只运行 1 次；候选范围为全图）
    _isolate_rng_for("TCI-Projection")
    results["TCI-Projection"] = run_baseline_with_repeats(
        run_baseline_tci_projection,
        hypergraph,
        target_nodes,
        budget,
        repeats=1,
        L=TCI_L,
        ell=TCI_ELL,
        lam=TARGETED_BASELINE_LAMBDA,
        candidate_policy=TCI_CANDIDATE_POLICY,
    )

    # 原始 GA：均匀随机初始化、固定交叉/变异概率、随机变异。
    # 与 CSG-GA 使用同一重复次数和同一条种子 base_seed + k*100 + run_idx。
    _isolate_rng_for("GA")
    print("\n运行原始GA（30 次独立运行）...")
    plain_ga_bundle = run_original_ga_with_repeats(
        hypergraph,
        target_nodes,
        budget,
        verbose_ga=False,
        base_seed=base_seed,
        repeats=repeats,
    )
    plain_fitness_list = [float(r.get("fitness", 0.0)) for r in plain_ga_bundle.get("repeat_runs", [])]
    plain_coverage_list = [float(r.get("target_coverage", 0.0)) for r in plain_ga_bundle.get("repeat_runs", [])]
    plain_suppression_list = [float(r.get("nontarget_suppression", 0.0)) for r in plain_ga_bundle.get("repeat_runs", [])]
    print(
        f"  原始GA 30次运行结果: 适应度={plain_ga_bundle['fitness']:.4f} ± {np.std(plain_fitness_list):.4f}, "
        f"覆盖率={plain_ga_bundle['target_coverage']:.4f} ± {np.std(plain_coverage_list):.4f}, "
        f"抑制率={plain_ga_bundle['nontarget_suppression']:.4f} ± {np.std(plain_suppression_list):.4f}"
    )
    results['GA'] = plain_ga_bundle

    # 8. CSG-GA（30 次独立运行：指标取均值；history 按代对 best/avg fitness 取均值）
    _isolate_rng_for("CSG-GA")
    print("\n运行CSG-GA（30 次独立运行）...")
    task_args = [
        (run_idx, hypergraph, target_nodes, budget, False, base_seed + budget * 100 + run_idx)
        for run_idx in range(repeats)
    ]
    run_results = _run_parallel_tasks(
        _run_improved_ga_repeat_worker,
        task_args,
        f"CSG-GA(k={budget})",
    )
    run_results = sorted(run_results, key=lambda item: int(item.get("index", 0)))
    ga_bundle = _aggregate_improved_ga_run_results(
        run_results, hypergraph, target_nodes, budget, base_seed, repeats=repeats
    )
    fitness_list = [float(r.get("fitness", 0.0)) for r in ga_bundle.get("repeat_runs", [])]
    coverage_list = [float(r.get("target_coverage", 0.0)) for r in ga_bundle.get("repeat_runs", [])]
    suppression_list = [float(r.get("nontarget_suppression", 0.0)) for r in ga_bundle.get("repeat_runs", [])]
    print(
        f"  改进GA 30次运行结果: 适应度={ga_bundle['fitness']:.4f} ± {np.std(fitness_list):.4f}, "
        f"覆盖率={ga_bundle['target_coverage']:.4f} ± {np.std(coverage_list):.4f}, "
        f"抑制率={ga_bundle['nontarget_suppression']:.4f} ± {np.std(suppression_list):.4f}"
    )
    results['CSG-GA'] = ga_bundle

    # 打印对比结果
    print("\n" + "=" * 60)
    print("算法性能对比结果:")
    print("=" * 60)
    print(f"{'算法':<15} {'适应度':<18} {'目标覆盖率':<12} {'非目标抑制率':<15} {'时间(秒)':<10}")
    print("-" * 60)

    for algo, res in results.items():
        std_f = float(res.get('std_fitness', 0.0))
        if std_f > 1e-9:
            fit_str = f"{res['fitness']:.4f}±{std_f:.4f}"
        else:
            fit_str = f"{res['fitness']:<18.4f}"
        print(f"{algo:<15} {fit_str:<18} {res['target_coverage']:<12.4f} "
              f"{res['nontarget_suppression']:<15.4f} {res['time']:<10.2f}")

    return results


# ============================== 实验结果持久化 ==============================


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
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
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
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# algorithm={algorithm}\n")
        f.write(f"# budget_k={budget_k}\n")
        f.write(f"# num_seeds={len(seed_ids)}\n")
        f.write(f"# seed_selection={seed_selection}\n")
        f.write(f"# num_repeats={num_repeats}\n\n")
        for sid in seed_ids:
            f.write(f"{sid}\n")


REPEAT_RUN_CSV_FIELDS = [
    "run_index", "seed", "fitness", "target_coverage", "nontarget_suppression",
    "new_activated_ratio",
    "target_influence", "nontarget_influence", "total_spread", "non_target_ratio",
    "runtime_sec", "ok", "error", "seed_node_ids", "surrogate_score",
]

SWEEP_ALL_RUNS_CSV_FIELDS = [
    "budget_pct", "budget_k", "effective_budget", "algorithm", "run_index", "seed",
    "fitness", "target_coverage", "nontarget_suppression", "new_activated_ratio",
    "target_influence", "nontarget_influence", "total_spread", "non_target_ratio",
    "runtime_sec", "ok", "error", "seed_node_ids", "surrogate_score",
]

SWEEP_POINT_SUMMARY_CSV_FIELDS = [
    "budget_pct", "budget_k", "effective_budget", "algorithm", "num_repeats",
    "fitness_mean", "fitness_std", "target_coverage_mean", "target_coverage_std",
    "nontarget_suppression_mean", "nontarget_suppression_std",
    "new_activated_ratio_mean", "new_activated_ratio_std",
    "non_target_ratio_mean", "non_target_ratio_std",
    "total_spread_mean", "total_spread_std",
    "target_influence_mean", "target_influence_std",
    "nontarget_influence_mean", "nontarget_influence_std",
    "runtime_sec_mean", "runtime_sec_std",
]

# 与 repeat_runs 列名一致。这些量在 RA / PSO / HyperIM-SS-T / GA / CSG-GA 的独立重复中随机波动。
STOCHASTIC_REPEAT_METRICS = (
    "fitness",
    "target_coverage",
    "nontarget_suppression",
    "new_activated_ratio",
    "non_target_ratio",
    "total_spread",
    "target_influence",
    "nontarget_influence",
    "runtime_sec",
)

BUDGET_SWEEP_CSV_FIELDS = [
    "budget_pct", "budget_k", "effective_budget", "algorithm",
    "fitness", "fitness_std",
    "target_coverage", "target_coverage_std",
    "non_target_ratio", "non_target_ratio_std",
    "total_spread", "total_spread_std",
    "nontarget_suppression", "nontarget_suppression_std",
    "new_activated_ratio", "new_activated_ratio_std",
]

CONVERGENCE_MEAN_CSV_FIELDS = [
    "generation",
    "best_fitness_mean", "best_fitness_std",
    "avg_fitness_mean", "avg_fitness_std",
]

COMPARATIVE_SUMMARY_CSV_FIELDS = [
    "algorithm",
    "fitness_mean", "fitness_std",
    "target_coverage", "target_coverage_std",
    "nontarget_suppression", "nontarget_suppression_std",
    "new_activated_ratio", "new_activated_ratio_std",
    "target_influence", "target_influence_std",
    "nontarget_influence", "nontarget_influence_std",
    "total_spread", "total_spread_std",
    "non_target_ratio", "non_target_ratio_std",
    "runtime_sec", "runtime_sec_std",
    "num_repeats", "seed_selection",
]


def _population_std(values: List[float]) -> float:
    """总体标准差，与既有 fitness_std 一样使用 np.std（ddof=0）。"""
    if not values:
        return 0.0
    return float(np.std(values))


def _repeat_metric_std(res: Dict[str, Any], field: str, fallback: float = 0.0) -> float:
    """由 repeat_runs 计算某指标的重复实验标准差。没有完整逐次记录时使用 fallback。"""
    rows = res.get("repeat_runs") or []
    if not rows:
        return float(fallback)
    values: List[float] = []
    for row in rows:
        if field not in row or row[field] is None or row[field] == "":
            return float(fallback)
        values.append(float(row[field]))
    return _population_std(values)


def _history_generation_std(
    histories: List[Dict[str, Any]], field: str, gen_idx: int
) -> Any:
    """同一代、跨独立运行的总体标准差。轨迹长度不一致时留空，不把缺失记成 0。"""
    if not histories:
        return ""
    values: List[float] = []
    for hist in histories:
        series = hist.get(field) or []
        if gen_idx >= len(series):
            return ""
        values.append(float(series[gen_idx]))
    return _population_std(values)


def _convergence_summary_rows(
    history: Dict[str, Any],
    histories: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    best_series = history.get("best_fitness") or []
    avg_series = history.get("avg_fitness") or []
    rows: List[Dict[str, Any]] = []
    for gen_idx, bf in enumerate(best_series):
        row: Dict[str, Any] = {
            "generation": gen_idx + 1,
            "best_fitness_mean": float(bf),
            "best_fitness_std": _history_generation_std(histories, "best_fitness", gen_idx),
        }
        if gen_idx < len(avg_series):
            row["avg_fitness_mean"] = float(avg_series[gen_idx])
            row["avg_fitness_std"] = _history_generation_std(histories, "avg_fitness", gen_idx)
        rows.append(row)
    return rows


def _budget_sweep_rows_with_std(
    sweep_rows: List[Dict[str, Any]],
    sweep_repeat_bundles: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """给预算扫描均值补上对应的重复实验标准差。找不到逐次结果时留空，不写成 0。"""
    lookup: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    for bundle in sweep_repeat_bundles or []:
        pct = int(bundle.get("budget_pct", 0))
        kb = int(bundle.get("budget_k", 0))
        for algo, res in (bundle.get("algorithms") or {}).items():
            lookup[(pct, kb, str(algo))] = res
    enriched: List[Dict[str, Any]] = []
    for row in sweep_rows:
        out = dict(row)
        res = lookup.get((
            int(row.get("budget_pct", 0)),
            int(row.get("budget_k", 0)),
            str(row.get("algorithm", "")),
        ))
        for field in (
            "fitness", "target_coverage", "non_target_ratio",
            "total_spread", "nontarget_suppression",
        ):
            out[field + "_std"] = "" if res is None else _repeat_metric_std(res, field)
        if res is None:
            out["new_activated_ratio"] = ""
            out["new_activated_ratio_std"] = ""
        else:
            out["new_activated_ratio"] = float(res["new_activated_ratio"])
            out["new_activated_ratio_std"] = _repeat_metric_std(res, "new_activated_ratio")
        enriched.append(out)
    return enriched


def _sweep_budget_subdir(budget_pct: int, budget_k: int) -> str:
    return f"pct_{int(budget_pct):02d}_k_{int(budget_k)}"


def _save_convergence_histories(
    conv_runs_dir: str,
    histories: List[Dict[str, Any]],
) -> None:
    os.makedirs(conv_runs_dir, exist_ok=True)
    for run_i, hist in enumerate(histories):
        run_best = hist.get("best_fitness") or []
        run_avg = hist.get("avg_fitness") or []
        run_rows = []
        for gen_idx, bf in enumerate(run_best):
            row = {"generation": gen_idx + 1, "best_fitness": float(bf)}
            if gen_idx < len(run_avg):
                row["avg_fitness"] = float(run_avg[gen_idx])
            run_rows.append(row)
        if run_rows:
            _write_csv(
                os.path.join(conv_runs_dir, f"run_{run_i}.csv"),
                ["generation", "best_fitness", "avg_fitness"],
                run_rows,
            )


def _save_per_run_seed_files(
    seeds_algo_dir: str,
    *,
    hypergraph: Hypergraph,
    algorithm: str,
    budget_k: int,
    repeat_runs: List[Dict[str, Any]],
    seeds_per_run: Optional[List[List]] = None,
) -> None:
    os.makedirs(seeds_algo_dir, exist_ok=True)
    for run_i, row in enumerate(repeat_runs):
        run_index = int(row.get("run_index", run_i))
        if seeds_per_run is not None and run_i < len(seeds_per_run):
            internal_seeds = list(seeds_per_run[run_i])
            orig_ids = _to_original_ids(hypergraph, internal_seeds)
        else:
            raw = row.get("seed_node_ids", "[]")
            try:
                orig_ids = json.loads(raw) if raw else []
            except json.JSONDecodeError:
                orig_ids = []
        _write_seed_file(
            os.path.join(seeds_algo_dir, f"run_{run_index:02d}.txt"),
            algorithm=algorithm,
            budget_k=budget_k,
            seed_ids=orig_ids,
            seed_selection=f"run_{run_index}",
            num_repeats=1,
        )


def _save_algorithm_repeat_artifacts(
    out_dir: str,
    *,
    hypergraph: Hypergraph,
    algorithm: str,
    budget_k: int,
    res: Dict[str, Any],
    csv_basename: Optional[str] = None,
) -> None:
    """保存单算法多次重复的 CSV、逐轮种子文件与（若适用）收敛曲线。"""
    repeat_runs = res.get("repeat_runs") or []
    if not repeat_runs:
        return
    os.makedirs(out_dir, exist_ok=True)
    name = csv_basename or f"{algorithm}_runs.csv"
    _write_csv(os.path.join(out_dir, name), REPEAT_RUN_CSV_FIELDS, repeat_runs)
    seeds_algo_dir = os.path.join(out_dir, "seeds", algorithm)
    _save_per_run_seed_files(
        seeds_algo_dir,
        hypergraph=hypergraph,
        algorithm=algorithm,
        budget_k=budget_k,
        repeat_runs=repeat_runs,
        seeds_per_run=res.get("seeds_per_run"),
    )
    if algorithm == "CSG-GA" and res.get("histories"):
        _save_convergence_histories(
            os.path.join(out_dir, "convergence_runs"),
            res.get("histories") or [],
        )
    elif algorithm == "GA" and res.get("histories"):
        _save_convergence_histories(
            os.path.join(out_dir, "convergence_runs_GA"),
            res.get("histories") or [],
        )


def _sweep_point_summary_rows(
    budget_pct: int,
    budget_k: int,
    effective_budget: int,
    algorithms: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for algo, res in sorted(algorithms.items()):
        repeat_runs = res.get("repeat_runs") or []
        n = len(repeat_runs)
        if n == 0:
            continue
        row: Dict[str, Any] = {
            "budget_pct": budget_pct,
            "budget_k": budget_k,
            "effective_budget": effective_budget,
            "algorithm": algo,
            "num_repeats": n,
        }
        for field in STOCHASTIC_REPEAT_METRICS:
            vals = [float(r.get(field, 0.0)) for r in repeat_runs]
            row[field + "_mean"] = float(np.mean(vals))
            row[field + "_std"] = float(np.std(vals))
        rows.append(row)
    return rows


def _save_sweep_repeat_bundles(
    exp_dir: str,
    *,
    hypergraph: Hypergraph,
    sweep_repeat_bundles: List[Dict[str, Any]],
) -> None:
    """保存多预算扫描下每个预算点、每个算法的全部重复运行明细。"""
    if not sweep_repeat_bundles:
        return

    sweep_runs_root = os.path.join(exp_dir, "budget_sweep_runs")
    all_run_rows: List[Dict[str, Any]] = []
    point_summary_rows: List[Dict[str, Any]] = []

    for bundle in sweep_repeat_bundles:
        pct = int(bundle.get("budget_pct", 0))
        kb = int(bundle.get("budget_k", 0))
        b_eff = int(bundle.get("effective_budget", kb))
        point_dir = os.path.join(sweep_runs_root, _sweep_budget_subdir(pct, kb))
        algorithms = bundle.get("algorithms") or {}

        for algo, res in sorted(algorithms.items()):
            _save_algorithm_repeat_artifacts(
                point_dir,
                hypergraph=hypergraph,
                algorithm=algo,
                budget_k=b_eff,
                res=res,
            )
            for row in res.get("repeat_runs") or []:
                all_run_rows.append({
                    "budget_pct": pct,
                    "budget_k": kb,
                    "effective_budget": b_eff,
                    "algorithm": algo,
                    **row,
                })

        point_summary_rows.extend(
            _sweep_point_summary_rows(pct, kb, b_eff, algorithms)
        )

    if all_run_rows:
        _write_csv(
            os.path.join(exp_dir, "budget_sweep_all_runs.csv"),
            SWEEP_ALL_RUNS_CSV_FIELDS,
            all_run_rows,
        )
    if point_summary_rows:
        _write_csv(
            os.path.join(exp_dir, "budget_sweep_point_summary.csv"),
            SWEEP_POINT_SUMMARY_CSV_FIELDS,
            point_summary_rows,
        )


def _comparative_row(algorithm: str, res: Dict[str, Any]) -> Dict[str, Any]:
    fitness_fallback = float(res.get("std_fitness", 0.0))
    return {
        "algorithm": algorithm,
        "fitness_mean": float(res.get("fitness", 0.0)),
        "fitness_std": _repeat_metric_std(res, "fitness", fitness_fallback),
        "target_coverage": float(res.get("target_coverage", 0.0)),
        "target_coverage_std": _repeat_metric_std(res, "target_coverage"),
        "nontarget_suppression": float(res.get("nontarget_suppression", 0.0)),
        "nontarget_suppression_std": _repeat_metric_std(res, "nontarget_suppression"),
        "new_activated_ratio": float(res.get("new_activated_ratio", 0.0)),
        "new_activated_ratio_std": _repeat_metric_std(res, "new_activated_ratio"),
        "target_influence": float(res.get("target_influence", 0.0)),
        "target_influence_std": _repeat_metric_std(res, "target_influence"),
        "nontarget_influence": float(res.get("nontarget_influence", 0.0)),
        "nontarget_influence_std": _repeat_metric_std(res, "nontarget_influence"),
        "total_spread": float(res.get("total_spread", 0.0)),
        "total_spread_std": _repeat_metric_std(res, "total_spread"),
        "non_target_ratio": float(res.get("non_target_ratio", 0.0)),
        "non_target_ratio_std": _repeat_metric_std(res, "non_target_ratio"),
        "runtime_sec": float(res.get("time", 0.0)),
        "runtime_sec_std": _repeat_metric_std(res, "runtime_sec"),
        "num_repeats": int(res.get("num_repeats", 1)),
        "seed_selection": str(res.get("seed_selection", "single_run")),
    }


def _comparative_json_entry(
    algorithm: str, res: Dict[str, Any], hypergraph: Hypergraph
) -> Dict[str, Any]:
    entry = _comparative_row(algorithm, res)
    entry["seeds"] = _to_original_ids(hypergraph, list(res.get("seeds", [])))
    return entry


def save_experiment_results(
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
    user_budget: int,
    budget: int,
    TR1: float,
    TR2: float,
    sweep_budget_pct: Optional[Tuple[int, ...]],
    sweep_budgets: Optional[List[int]],
    sweep_rows: Optional[List[Dict[str, Any]]],
    sweep_meta_points: Optional[List[Dict[str, Any]]],
    sweep_repeat_bundles: Optional[List[Dict[str, Any]]] = None,
    results: Dict[str, Dict],
) -> str:
    """将一次实验的完整结果写入 exp_results/Real_Hypergraph/{hypergraph_stem}/。"""
    figures_dir = os.path.join(exp_dir, "figures")
    seeds_dir = os.path.join(exp_dir, "seeds")
    conv_runs_dir = os.path.join(exp_dir, "convergence_runs")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(seeds_dir, exist_ok=True)
    os.makedirs(conv_runs_dir, exist_ok=True)

    target_ids_orig = _to_original_ids(hypergraph, sorted(target_nodes, key=lambda x: (str(type(x)), str(x))))
    target_ratio = len(target_nodes) / hypergraph.node_count if hypergraph.node_count else 0.0

    _write_json(os.path.join(exp_dir, "run_meta.json"), {
        "run_started_at": run_started_at,
        "run_finished_at": run_finished_at,
        "script_name": os.path.basename(script_path),
        "script_path": os.path.abspath(script_path),
        "script_sha256": _file_sha256(script_path),
        "data_file": os.path.abspath(data_file),
        "hypergraph_stem": hypergraph_stem,
        "exp_dir": os.path.abspath(exp_dir),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "random_global_seed": 42,
        "parallel_workers_env": os.environ.get("HG_IM_MAX_WORKERS", ""),
    })

    target_method_name = method_used
    max_ratio = 0.3 if target_method_choice == "1" else None
    top_ratio = 0.5 if target_method_choice == "2" else None
    _write_json(os.path.join(exp_dir, "experiment_config.json"), {
        "budget_k": budget,
        "user_budget": user_budget,
        "effective_budget": budget,
        "target_method_choice": target_method_choice,
        "target_method_name": target_method_name,
        "target_max_ratio": max_ratio,
        "target_top_ratio": top_ratio,
        "Tr1": TR1,
        "Tr2": TR2,
        "lambda": 1.0,
        "ga_pop_size": 128,
        "ga_elite_ratio": 0.05,
        "ga_population_update": "ceil_elites_fill_remaining",
        "failure_policy": "abort_incomplete_repeat_group",
        "ga_max_generations": GA_MAX_GENERATIONS,
        "original_ga_pop_size": 128,
        "original_ga_max_generations": GA_MAX_GENERATIONS,
        "original_ga_initializer": "uniform",
        "original_ga_adaptive": False,
        "original_ga_mutation": "uniform",
        "original_ga_crossover_prob": 0.9,
        "original_ga_mutation_prob": 0.1,
        "original_ga_tournament_size": 3,
        "original_ga_repeats": 30,
        "pso_pop_size": results.get("PSO", {}).get("algorithm_parameters", {}).get("pop_size", PSO_POP_SIZE),
        "pso_max_iterations": results.get("PSO", {}).get("algorithm_parameters", {}).get("max_iter", PSO_MAX_ITERATIONS),
        "hedv_beta": HEDV_BETA,
        "hyperim_rr_per_group": HYPERIM_RR_PER_GROUP,
        "hyperim_probability_mode": HYPERIM_PROBABILITY_MODE,
        "hyperim_repeats": HYPERIM_REPEATS,
        "tci_L": TCI_L,
        "tci_ell": TCI_ELL,
        "tci_candidate_policy": TCI_CANDIDATE_POLICY,
        "targeted_baseline_lambda": TARGETED_BASELINE_LAMBDA,
        "targeted_baseline_candidate_scope": "all_nodes",
        "comparative_repeats": max((int(r.get("num_repeats", 1)) for r in results.values()), default=0),
        "comparative_repeats_by_algorithm": {name: int(r.get("num_repeats", 1)) for name, r in results.items()},
        "ra_inner_trials": 1,
        "sweep_budget_pct": list(sweep_budget_pct) if sweep_budget_pct else None,
        "sweep_budget_k": sweep_budgets,
        "seed_isolation_note": "per-algorithm zlib.adler32(name) offset",
    })

    _write_json(os.path.join(exp_dir, "hypergraph_stats.json"), _hypergraph_stats_dict(hypergraph))

    _write_json(os.path.join(exp_dir, "target_nodes.json"), {
        "target_ids": target_ids_orig,
        "count": len(target_nodes),
        "ratio": target_ratio,
        "method": method_used,
    })
    with open(os.path.join(exp_dir, "target_nodes.txt"), "w", encoding="utf-8") as f:
        for tid in target_ids_orig:
            f.write(f"{tid}\n")

    if hypergraph.use_mapping:
        _write_json(os.path.join(exp_dir, "node_id_mapping.json"), node_mapping_payload(hypergraph))

    _write_json(os.path.join(exp_dir, "metrics_definition.json"), {
        "fitness": "target_coverage - lambda * non_target_ratio",
        "target_coverage": "target_influence / |T|",
        "nontarget_suppression": "1 - nontarget_influence / |T_bar|",
        "new_activated_ratio": "target_coverage - |seeds ∩ T| / |T|",
        "non_target_ratio": "nontarget_influence / |T_bar|",
        "total_spread": "(target_influence + nontarget_influence) / |V|",
        "lambda": 1.0,
        "propagation_model": "deterministic linear threshold (activation_rule)",
        "thresholds": "node: ceil(degree*Tr2), hyperedge: ceil(hdegree*Tr1)",
        "surrogate_score": "selection proxy of HEDV-Greedy-T, HyperIM-SS-T and TCI-Projection; not the reported fitness",
        "repeat_std": (
            "population standard deviation np.std (ddof=0) across independent repeats, "
            "the same definition as fitness_std. Stochastic methods are RA, PSO, "
            "HyperIM-SS-T, GA and CSG-GA. A deterministic method run once has std 0. "
            "A missing repeat trace is left blank and is not recorded as 0."
        ),
    })

    comp_rows = [_comparative_row(algo, res) for algo, res in sorted(results.items())]
    _write_csv(
        os.path.join(exp_dir, "comparative_summary.csv"),
        COMPARATIVE_SUMMARY_CSV_FIELDS,
        comp_rows,
    )
    _write_json(
        os.path.join(exp_dir, "comparative_summary.json"),
        {
            algo: _comparative_json_entry(algo, res, hypergraph)
            for algo, res in sorted(results.items())
        },
    )

    for algo, res in results.items():
        orig_seeds = _to_original_ids(hypergraph, list(res.get("seeds", [])))
        _write_seed_file(
            os.path.join(seeds_dir, f"{algo}.txt"),
            algorithm=algo,
            budget_k=budget,
            seed_ids=orig_seeds,
            seed_selection=str(res.get("seed_selection", "single_run")),
            num_repeats=int(res.get("num_repeats", 1)),
        )

    for algo, res in results.items():
        repeat_runs = res.get("repeat_runs")
        if not repeat_runs:
            continue
        csv_name = f"{algo}_runs.csv"
        _write_csv(os.path.join(exp_dir, csv_name), REPEAT_RUN_CSV_FIELDS, repeat_runs)
        _save_per_run_seed_files(
            os.path.join(seeds_dir, algo),
            hypergraph=hypergraph,
            algorithm=algo,
            budget_k=budget,
            repeat_runs=repeat_runs,
            seeds_per_run=res.get("seeds_per_run"),
        )

    if "CSG-GA" in results:
        conv_rows = _convergence_summary_rows(
            results["CSG-GA"].get("history") or {},
            results["CSG-GA"].get("histories") or [],
        )
        if conv_rows:
            _write_csv(
                os.path.join(exp_dir, "convergence_mean.csv"),
                CONVERGENCE_MEAN_CSV_FIELDS,
                conv_rows,
            )
        _save_convergence_histories(
            conv_runs_dir,
            results["CSG-GA"].get("histories") or [],
        )

    if "GA" in results:
        conv_rows = _convergence_summary_rows(
            results["GA"].get("history") or {},
            results["GA"].get("histories") or [],
        )
        if conv_rows:
            _write_csv(
                os.path.join(exp_dir, "GA_convergence_mean.csv"),
                CONVERGENCE_MEAN_CSV_FIELDS,
                conv_rows,
            )
        _save_convergence_histories(
            os.path.join(exp_dir, "convergence_runs_GA"),
            results["GA"].get("histories") or [],
        )

    if sweep_rows:
        _write_csv(
            os.path.join(exp_dir, "budget_sweep.csv"),
            BUDGET_SWEEP_CSV_FIELDS,
            _budget_sweep_rows_with_std(sweep_rows, sweep_repeat_bundles),
        )
    if sweep_meta_points is not None:
        _write_json(os.path.join(exp_dir, "budget_sweep_meta.json"), {"points": sweep_meta_points})

    if sweep_repeat_bundles:
        _save_sweep_repeat_bundles(
            exp_dir,
            hypergraph=hypergraph,
            sweep_repeat_bundles=sweep_repeat_bundles,
        )

    if "CSG-GA" in results:
        imp_fit = float(results["CSG-GA"]["fitness"])
        imp_std = _repeat_metric_std(
            results["CSG-GA"], "fitness", float(results["CSG-GA"].get("std_fitness", 0.0))
        )
        imp_rows = []
        for algo, res in sorted(results.items()):
            if algo == "CSG-GA":
                continue
            base_fit = float(res.get("fitness", 0.0))
            if base_fit > 0:
                rel = (imp_fit - base_fit) / base_fit * 100.0
            else:
                rel = None
            imp_rows.append({
                "baseline": algo,
                "improved_fitness": imp_fit,
                "improved_fitness_std": imp_std,
                "baseline_fitness": base_fit,
                "baseline_fitness_std": _repeat_metric_std(
                    res, "fitness", float(res.get("std_fitness", 0.0))
                ),
                "relative_improvement_pct": rel,
            })
        _write_csv(
            os.path.join(exp_dir, "improvement_over_baselines.csv"),
            [
                "baseline", "improved_fitness", "improved_fitness_std",
                "baseline_fitness", "baseline_fitness_std", "relative_improvement_pct",
            ],
            imp_rows,
        )

    for fig_name in ("convergence_curve", "algorithm_comparison", "fig_multi_budget_sweep"):
        for ext in (".png", ".pdf"):
            src = os.path.join(figures_dir, fig_name + ext)
            if not os.path.isfile(src):
                alt = os.path.join(_project_data_dir(), fig_name + ext)
                if os.path.isfile(alt):
                    shutil.copy2(alt, src)

    readme_path = os.path.join(exp_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(f"# Experiment: {hypergraph_stem}\n\n")
        f.write(f"- Data: `{data_file}`\n")
        f.write(f"- Budget k: {budget}\n")
        f.write(f"- Target method: {method_used}\n")
        f.write(f"- Thresholds Tr1={TR1}, Tr2={TR2}\n")
        f.write(f"- Started: {run_started_at}\n")
        f.write(f"- Finished: {run_finished_at}\n\n")
        f.write(
            "Main tables: `comparative_summary.csv`, `budget_sweep.csv`, "
            "`improved_ga_runs.csv`, `budget_sweep_all_runs.csv`, `budget_sweep_point_summary.csv`.\n"
        )
        f.write("Per-run seeds: `seeds/<algorithm>/run_XX.txt`; sweep detail: `budget_sweep_runs/`.\n")
        f.write(
            "Added baselines: HEDV-Greedy-T and TCI-Projection run once; "
            "HyperIM-SS-T is averaged over 30 independent runs. "
            "GA is the unmodified genetic algorithm and, like CSG-GA, is averaged over 30 independent runs "
            "that share the seed schedule base_seed + k*100 + run_index. "
            "Reported fitness is the shared dual-threshold objective; "
            "`surrogate_score` is diagnostic only.\n"
        )
        f.write(
            "Stochastic methods (RA, PSO, HyperIM-SS-T, GA, CSG-GA) store a population "
            "standard deviation (np.std, ddof=0) beside every reported mean in "
            "`comparative_summary.csv`, `budget_sweep.csv`, `budget_sweep_point_summary.csv`, "
            "`improvement_over_baselines.csv`, `convergence_mean.csv` and `GA_convergence_mean.csv`. "
            "Deterministic single-run methods have std 0. Per-run traces remain in `*_runs.csv` "
            "and `budget_sweep_all_runs.csv`.\n"
        )
        f.write("GA convergence: `GA_convergence_mean.csv`, `convergence_runs_GA/`.\n")
        f.write("Figures: `figures/`.\n")

    return exp_dir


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


def _project_data_dir() -> str:
    """本程序所在目录（即项目目录，用于放置/解析数据文件）。"""
    return os.path.dirname(os.path.abspath(__file__))


def _list_data_files_in_project(base_dir: str) -> List[str]:
    """列出 base_dir 下扩展名为 .csv / .txt 的普通文件（供提示，非必选）。"""
    names: List[str] = []
    try:
        for name in sorted(os.listdir(base_dir)):
            low = name.lower()
            if low.endswith(".csv") or low.endswith(".txt"):
                path = os.path.join(base_dir, name)
                if os.path.isfile(path):
                    names.append(name)
    except OSError:
        pass
    return names


def _resolve_user_data_path(raw: str, base_dir: str) -> Optional[str]:
    """
    解析用户输入的数据路径。
    - 相对路径/文件名：仅在 base_dir 下查找，且须落在该目录内（防止 .. 跳出目录）。
    - 绝对路径：任意位置已存在的 .csv / .txt 均可。
    """
    s = raw.strip().strip('"').strip("'")
    if not s:
        return None
    base_dir = os.path.abspath(base_dir)
    if os.path.isabs(s):
        cand = os.path.abspath(os.path.normpath(s))
    else:
        cand = os.path.abspath(os.path.normpath(os.path.join(base_dir, s)))

    if not os.path.isfile(cand):
        return None
    ext = os.path.splitext(cand)[1].lower()
    if ext not in (".csv", ".txt"):
        return None

    if not os.path.isabs(s):
        try:
            base_real = os.path.realpath(base_dir)
            cand_real = os.path.realpath(cand)
            if os.path.commonpath([cand_real, base_real]) != base_real:
                return None
        except (OSError, ValueError):
            return None

    return os.path.normpath(cand)


def get_user_input():
    """获取用户输入的交互函数"""
    print("\n=== 实验参数配置 ===")

    # 1. 数据文件输入（项目目录下任意 .csv / .txt 文件名或绝对路径）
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

    # 2. 预算输入
    print("\n2. 种子节点预算配置")
    while True:
        try:
            budget = int(input("请输入种子节点预算 k (正整数，推荐 10-50): "))
            if budget > 0:
                break
            else:
                print("预算必须是正整数")
        except ValueError:
            print("请输入有效数字")

    # 3. 目标节点定义方式选择
    print("\n3. 目标节点定义方式")
    print("请选择目标节点定义方式：")
    print("  1. 谱聚类/社区发现方法（默认，eigengap 自动确定 K；选取不超过总节点数30%的最大社区）")
    print("  2. 超度排名前50%方法（选择所有节点中超度排行前50%的节点）")
    target_method_choice = input("请输入选择 (1/2，直接回车默认1): ").strip()
    if target_method_choice not in ("1", "2"):
        if target_method_choice:
            print("输入无效，将默认使用谱聚类/社区发现方法。")
        target_method_choice = "1"

    return data_file, budget, target_method_choice


def _stdin_is_interactive() -> bool:
    """无终端时 input() 会直接 EOFError，服务器作业必须改走命令行参数。"""
    try:
        return bool(sys.stdin.isatty())
    except Exception:
        return False


def _positive_budget(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须是正整数") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("必须是正整数")
    return value


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="HyperGraph_IM_ImprovedGA.py",
        description="基于超图的单目标影响力最大化：CSG-GA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "不带任何参数、且当前是交互终端时，仍逐项询问。\n"
            "服务器上没有终端，请写全参数，例如：\n"
            "  python HyperGraph_IM_ImprovedGA.py --data 数据文件.csv --budget 20 "
            "--target-method 1 --budget-overflow keep\n"
            "目标节点数小于 k 时必须给出 --budget-overflow：\n"
            "  keep    保持原预算，不足的种子从非目标节点补充\n"
            "  shrink  把预算改为目标节点数"
        ),
    )
    parser.add_argument(
        "--data",
        dest="data_file",
        default=None,
        help="数据文件：脚本目录下的 .csv/.txt 文件名，或绝对路径",
    )
    parser.add_argument(
        "--budget",
        type=_positive_budget,
        default=None,
        help="种子节点预算 k，正整数",
    )
    parser.add_argument(
        "--target-method",
        dest="target_method",
        choices=("1", "2"),
        default="1",
        help="1 为谱聚类（省略时使用），2 为超度排名前 50%%",
    )
    parser.add_argument(
        "--budget-overflow",
        dest="budget_overflow",
        choices=("keep", "shrink"),
        default=None,
        help="仅当目标节点数小于 k 时生效：keep 保持预算，shrink 改为目标节点数",
    )
    return parser


def _require_data_file(raw: str) -> str:
    """命令行数据路径只检查一次，不合格就退出，不再等待重新输入。"""
    base_dir = _project_data_dir()
    resolved = _resolve_user_data_path(raw, base_dir)
    if resolved:
        return resolved
    text = raw.strip().strip('"').strip("'")
    ext = os.path.splitext(text)[1].lower()
    if not text:
        reason = "路径为空。"
    elif ext not in (".csv", ".txt"):
        reason = "仅支持扩展名为 .csv 或 .txt 的文件。"
    else:
        reason = "未找到该文件，或相对路径跳出了脚本所在目录。"
    listed = _list_data_files_in_project(base_dir)
    hint = ""
    if listed:
        hint = "\n脚本目录下现有数据文件: " + ", ".join(listed)
    print(
        f"数据文件不可用: {raw}\n{reason}\n脚本目录: {base_dir}{hint}",
        file=sys.stderr,
    )
    raise SystemExit(2)


def resolve_run_config(
    argv: Optional[List[str]] = None,
) -> Tuple[str, int, str, Optional[str], bool]:
    """返回数据文件、预算、目标定义、预算超出策略，以及是否仍走键盘询问。

    没有任何参数且标准输入是终端时，保持原来的逐项询问。
    其余情况全部来自命令行，不再调用 input()。
    """
    if argv is None:
        argv = sys.argv[1:]
    parser = _build_argument_parser()
    if not argv and _stdin_is_interactive():
        data_file, budget, target_method = get_user_input()
        return data_file, budget, target_method, None, True

    args = parser.parse_args(argv)
    missing = []
    if not args.data_file:
        missing.append("--data")
    if args.budget is None:
        missing.append("--budget")
    if missing:
        if not argv and not _stdin_is_interactive():
            lead = "当前没有交互终端，不能询问键盘输入。"
        else:
            lead = "命令行参数不完整。"
        parser.print_usage(sys.stderr)
        print(
            lead + "\n缺少必填参数: " + "、".join(missing) + "。\n"
            "示例：python HyperGraph_IM_ImprovedGA.py --data 数据文件.csv --budget 20 "
            "--target-method 1 --budget-overflow keep",
            file=sys.stderr,
        )
        raise SystemExit(2)
    data_file = _require_data_file(args.data_file)
    return data_file, args.budget, args.target_method, args.budget_overflow, False


def main():
    """主函数"""
    print("=" * 60)
    print("基于超图的单目标影响力最大化：CSG-GA")
    print("支持文本节点ID的CSV格式数据集")
    print("=" * 60)

    data_file, user_budget, target_method_choice, budget_overflow, interactive_input = resolve_run_config()
    # 超图显示名：数据文件名去掉后缀（用于图表标题）
    hypergraph_stem = os.path.splitext(os.path.basename(data_file))[0].strip() or "dataset"

    run_started_at = datetime.datetime.now().isoformat(timespec="seconds")
    exp_dir = make_run_directory(hypergraph_stem, os.path.splitext(os.path.basename(__file__))[0])
    os.environ["HG_IM_ERROR_DIR"] = os.path.join(exp_dir, "errors")
    os.makedirs(exp_dir, exist_ok=True)
    figures_dir = os.path.join(exp_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)
    _log_file = open(os.path.join(exp_dir, "console_log.txt"), "w", encoding="utf-8")
    _orig_stdout = sys.stdout
    sys.stdout = _StdoutTee(_orig_stdout, _log_file)
    try:
        if not interactive_input:
            print("运行参数来自命令行。")
            print(f"  数据文件: {data_file}")
            print(f"  预算 k: {user_budget}")
            print(f"  目标定义方式: {target_method_choice}")
            if budget_overflow:
                print(f"  预算超出目标节点数时: {budget_overflow}")
        sweep_rows: List[Dict[str, Any]] = []
        sweep_meta_points: List[Dict[str, Any]] = []
        sweep_repeat_bundles: List[Dict[str, Any]] = []
        sweep_budget_pct: Optional[Tuple[int, ...]] = None
        sweep_budgets: Optional[List[int]] = None

        # 1. 加载或创建超图
        print(f"\n1. 构建超图...")
        print(f"正在加载文件: {data_file}")

        hypergraph = None
        try:
            hypergraph = load_hypergraph_from_file(data_file, has_attributes=False)
        except Exception as e:
            print(f"加载文件时出错: {e}")
            print("请确保数据文件存在且格式正确")
            sys.exit(1)

        print(f"成功加载超图")
        print(f"超图统计: {hypergraph.node_count}个节点, {hypergraph.edge_count}个超边")

        if hypergraph.use_mapping:
            print("注意: 使用了节点ID映射（文本节点ID已转换为数值ID）")

        # 2. 定义目标节点集
        print(f"\n2. 定义目标节点集...")

        if target_method_choice == "2":
            print("使用超度排名前50%方法定义目标节点集...")
            target_nodes, method_used = define_target_top_hyperdegree(hypergraph, top_ratio=0.5)
        else:
            print("使用谱聚类/社区发现方法定义目标节点集...")
            target_nodes, method_used = define_target_simple(hypergraph, max_ratio=0.3)

        if hypergraph.node_count == 0:
            print(f"使用的方法: {method_used}")
            print(f"目标节点数: {len(target_nodes)}")
            print("错误: 超图中没有节点，无法继续运行")
            sys.exit(1)

        print(f"使用的方法: {method_used}")
        print(f"目标节点数: {len(target_nodes)} (占总节点 {len(target_nodes) / hypergraph.node_count * 100:.1f}%)")

        if not target_nodes or len(target_nodes) >= len(hypergraph.nodes):
            raise ValueError("Target and non-target sets must both be nonempty; choose a different target definition/ratio.")

        # 3. 验证预算
        budget = user_budget
        if len(target_nodes) < budget:
            print(f"\n警告: 目标节点数({len(target_nodes)})小于用户预算({budget})")
            if interactive_input:
                adjust = input("是否自动调整预算为目标节点数? (y/n): ").strip().lower()
                overflow = "shrink" if adjust == "y" else "keep"
            else:
                overflow = budget_overflow
                if overflow not in ("keep", "shrink"):
                    print(
                        "目标节点数小于预算，且未指定 --budget-overflow。\n"
                        "请加上 --budget-overflow keep（保持原预算，不足的种子从非目标节点补充）"
                        "或 --budget-overflow shrink（把预算改为目标节点数）后重新运行。"
                    )
                    sys.exit(2)
            if overflow == "shrink":
                budget = len(target_nodes)
                print(f"预算调整为: {budget}")
            else:
                print("继续使用用户指定的预算")
                print("注意: 如果预算大于目标节点数，算法将补充非目标节点")

        _validate_seed_budget(hypergraph, budget)

        print(f"\n最终配置:")
        print(f"  数据文件: {data_file}")
        print(f"  预算: {budget}")
        method_note = "（谱聚类 K：eigengap 自动）" if method_used == "spectral-improved" else "（超度排名前50%）"
        print(f"  目标定义方法: {method_used}{method_note}")
        print(f"  目标节点数: {len(target_nodes)}")

        # 2.5 线性传播阈值
        # 可用环境变量 HG_IM_TR1 / HG_IM_TR2 设置阈值
##修改阈值
        TR1 = float(os.environ.get("HG_IM_TR1", "0.5"))
        TR2 = float(os.environ.get("HG_IM_TR2", "0.5"))
        print(f"\n2.5 使用线性传播阈值 Tr1={TR1}, Tr2={TR2}...")
        hypergraph.compute_thresholds(Tr1=TR1, Tr2=TR2)
        # Validate all baseline imports before starting expensive repeat groups.
        _load_targeted_baseline_api()

        # 2.6 多预算扫描（改进 GA 与全部基线），并绘制对比折线图（不改变后续单预算对比实验）
        # 横轴为占全图节点数的比例 {2%,…,10%}，实际种子数 k = round(比例 × |V|)，至少为 1
        if len(target_nodes) > 0:
            SWEEP_BUDGET_PCT = (2, 4, 6, 8, 10)
            sweep_budget_pct = SWEEP_BUDGET_PCT
            n_all_nodes = len(hypergraph.nodes)
            if n_all_nodes <= 0:
                sweep_budgets = [0] * len(SWEEP_BUDGET_PCT)
            else:
                sweep_budgets = [
                    percentage_seed_budget(n_all_nodes, p) for p in SWEEP_BUDGET_PCT
                ]
            sweep_x_pct = list(SWEEP_BUDGET_PCT)
            pct_k_pairs = list(zip(SWEEP_BUDGET_PCT, sweep_budgets))
            print(
                f"\n2.6 多预算性能扫描（占全图节点比例 {list(SWEEP_BUDGET_PCT)}% → 实际 k={sweep_budgets}，"
                f"|V|={n_all_nodes}，含基线与改进 GA）..."
            )

            baseline_functions = {
                "RA": lambda h, t, b, base_seed: run_baseline_with_repeats(
                    run_baseline_random,
                    h,
                    t,
                    b,
                    repeats=30,
                    n_trials=1,
                    repeat_seed_salt=_baseline_seed_offset("RA"),
                    base_seed=base_seed,
                ),
                "HD": lambda h, t, b: run_baseline_with_repeats(
                    run_baseline_degree, h, t, b, repeats=1
                ),
                "NC": lambda h, t, b: run_baseline_with_repeats(
                    run_neighbor_priority, h, t, b, repeats=1
                ),
                "PR": lambda h, t, b: run_baseline_with_repeats(
                    run_baseline_pagerank, h, t, b, repeats=1
                ),
                "AHD": lambda h, t, b: run_baseline_with_repeats(
                    run_baseline_adaptive_degree, h, t, b, repeats=1
                ),
                "ANC": lambda h, t, b: run_baseline_with_repeats(
                    run_adaptive_neighbor_priority, h, t, b, repeats=1
                ),
                "APR": lambda h, t, b: run_baseline_with_repeats(
                    run_baseline_adaptive_pagerank, h, t, b, repeats=1
                ),
                "PSO": lambda h, t, b, base_seed: run_baseline_with_repeats(
                    run_baseline_pso,
                    h,
                    t,
                    b,
                    repeats=30,
                    pop_size=PSO_POP_SIZE,
                    max_iter=PSO_MAX_ITERATIONS,
                    repeat_seed_salt=_baseline_seed_offset("PSO"),
                    base_seed=base_seed,
                ),
                "HEDV-Greedy-T": lambda h, t, b: run_baseline_with_repeats(
                    run_baseline_hedv_greedy_t,
                    h,
                    t,
                    b,
                    repeats=1,
                    beta=HEDV_BETA,
                    lam=TARGETED_BASELINE_LAMBDA,
                ),
                "HyperIM-SS-T": lambda h, t, b, base_seed: run_baseline_with_repeats(
                    run_baseline_hyperim_ss_t,
                    h,
                    t,
                    b,
                    repeats=HYPERIM_REPEATS,
                    base_seed=base_seed,
                    repeat_seed_salt=_baseline_seed_offset("HyperIM-SS-T"),
                    rr_per_group=HYPERIM_RR_PER_GROUP,
                    probability_mode=HYPERIM_PROBABILITY_MODE,
                    lam=TARGETED_BASELINE_LAMBDA,
                ),
                "TCI-Projection": lambda h, t, b: run_baseline_with_repeats(
                    run_baseline_tci_projection,
                    h,
                    t,
                    b,
                    repeats=1,
                    L=TCI_L,
                    ell=TCI_ELL,
                    lam=TARGETED_BASELINE_LAMBDA,
                    candidate_policy=TCI_CANDIDATE_POLICY,
                ),
                "GA": lambda h, t, b, base_seed: run_original_ga_with_repeats(
                    h,
                    t,
                    b,
                    verbose_ga=False,
                    base_seed=base_seed,
                    repeats=30,
                ),
            }

            algo_metrics = {
                alg: {
                    "fitness": [],
                    "coverage": [],
                    "non_target_ratio": [],
                    "total_spread": [],
                    "suppression": [],
                }
                for alg in list(baseline_functions.keys()) + ["CSG-GA"]
            }

            total_nodes_main = len(hypergraph.nodes)
            total_target_main = len(target_nodes)
            total_nontarget_main = total_nodes_main - total_target_main

            for pct, kb in pct_k_pairs:
                b_eff = kb
                if b_eff < 1:
                    for alg in algo_metrics:
                        algo_metrics[alg]["fitness"].append(0.0)
                        algo_metrics[alg]["coverage"].append(0.0)
                        algo_metrics[alg]["non_target_ratio"].append(0.0)
                        algo_metrics[alg]["total_spread"].append(0.0)
                        algo_metrics[alg]["suppression"].append(0.0)
                    print(f"  {pct}% → k={kb}: 跳过（有效预算 < 1）")
                    continue

                if b_eff < kb:
                    print(
                        f"  {pct}% → k={kb}: 目标节点数为 {len(target_nodes)}，实际使用预算 {b_eff}"
                    )

                seed_tag = 42 + int(pct) * 1000 + int(kb)
                ga_base_seed = seed_tag
                sweep_meta_points.append({
                    "budget_pct": pct,
                    "budget_k": kb,
                    "effective_budget": b_eff,
                    "seed_tag": seed_tag,
                    "ga_base_seed": ga_base_seed,
                    "n_repeats_improved_ga": 30,
                    "n_repeats_ga": 30,
                    "n_repeats_ra": 30,
                    "n_repeats_pso": 30,
                    "n_repeats_hyperim_ss_t": HYPERIM_REPEATS,
                    "n_repeats_deterministic": 1,
                })
                point_algorithms: Dict[str, Dict[str, Any]] = {}

                # 旧版策略：改进 GA 单独一条随机源（与后续基线隔离）
                random.seed(seed_tag)
                np.random.seed(seed_tag)
                ga_res = run_improved_ga_with_repeats(
                    hypergraph, target_nodes, b_eff, verbose_ga=False, base_seed=ga_base_seed
                )
                point_algorithms["CSG-GA"] = ga_res
                ga_fitness = float(ga_res.get("fitness", 0.0))
                ga_cov = float(ga_res.get("target_coverage", 0.0))
                ga_sup = float(ga_res.get("nontarget_suppression", 0.0))
                ga_spread = float(ga_res.get("total_spread", 0.0))
                if total_nontarget_main > 0:
                    ga_target_inf = ga_cov * total_target_main
                    ga_nontarget_inf = ga_spread * total_nodes_main - ga_target_inf
                    ga_non_target_ratio = max(0.0, ga_nontarget_inf) / total_nontarget_main
                else:
                    ga_non_target_ratio = 0.0
                algo_metrics["CSG-GA"]["fitness"].append(ga_fitness)
                algo_metrics["CSG-GA"]["coverage"].append(ga_cov)
                algo_metrics["CSG-GA"]["non_target_ratio"].append(ga_non_target_ratio)
                algo_metrics["CSG-GA"]["total_spread"].append(ga_spread)
                algo_metrics["CSG-GA"]["suppression"].append(ga_sup)
                print(
                    f"  {pct}% → k={kb} (有效预算 {b_eff}) | CSG-GA: fitness={ga_fitness:.4f}, "
                    f"cov={ga_cov:.4f}, nontarget_ratio={ga_non_target_ratio:.4f}, "
                    f"spread={ga_spread:.4f}, sup={ga_sup:.4f}"
                )

                for alg_name, func in baseline_functions.items():
                    try:
                        # 旧版策略：每个基线调用前单独 seed，避免全局 RNG 串联
                        seed_off = _baseline_seed_offset(alg_name)
                        random.seed(seed_tag + seed_off)
                        np.random.seed(seed_tag + seed_off)
                        if alg_name in ("RA", "PSO", "HyperIM-SS-T", "GA"):
                            res = func(hypergraph, target_nodes, b_eff, seed_tag)
                        else:
                            res = func(hypergraph, target_nodes, b_eff)
                        point_algorithms[alg_name] = res
                        fitness = res.get("fitness", 0.0)
                        coverage = res.get("target_coverage", 0.0)
                        suppression = res.get("nontarget_suppression", 0.0)
                        total_spread = float(res.get("total_spread", 0.0))
                        non_target_ratio = float(res.get("non_target_ratio", 0.0))
                    except Exception:
                        raise
                    algo_metrics[alg_name]["fitness"].append(fitness)
                    algo_metrics[alg_name]["coverage"].append(coverage)
                    algo_metrics[alg_name]["non_target_ratio"].append(non_target_ratio)
                    algo_metrics[alg_name]["total_spread"].append(total_spread)
                    algo_metrics[alg_name]["suppression"].append(suppression)

                for alg_name in algo_metrics:
                    idx = len(algo_metrics[alg_name]["fitness"]) - 1
                    sweep_rows.append({
                        "budget_pct": pct,
                        "budget_k": kb,
                        "effective_budget": b_eff,
                        "algorithm": alg_name,
                        "fitness": algo_metrics[alg_name]["fitness"][idx],
                        "target_coverage": algo_metrics[alg_name]["coverage"][idx],
                        "non_target_ratio": algo_metrics[alg_name]["non_target_ratio"][idx],
                        "total_spread": algo_metrics[alg_name]["total_spread"][idx],
                        "nontarget_suppression": algo_metrics[alg_name]["suppression"][idx],
                    })

                sweep_repeat_bundles.append({
                    "budget_pct": pct,
                    "budget_k": kb,
                    "effective_budget": b_eff,
                    "seed_tag": seed_tag,
                    "ga_base_seed": ga_base_seed,
                    "algorithms": point_algorithms,
                })

                _save_sweep_repeat_bundles(exp_dir, hypergraph=hypergraph,
                                           sweep_repeat_bundles=sweep_repeat_bundles)

                if pct in (2, 6, 10):
                    print(f"    基线摘要 ({pct}% → k={kb}, 有效预算 {b_eff}):")
                    for alg in baseline_functions:
                        print(f"      {alg}: fitness={algo_metrics[alg]['fitness'][-1]:.4f}")

            random.seed(42)
            np.random.seed(42)

            def _global_ylim_for_metric(metric_key: str) -> Optional[Tuple[float, float]]:
                flat: List[float] = []
                for series in algo_metrics.values():
                    flat.extend(float(v) for v in series.get(metric_key, []))
                if not flat:
                    return None
                gmin, gmax = min(flat), max(flat)
                vmin = max(0.0, gmin * 0.9)
                vmax = gmax * 1.1
                if vmax <= vmin:
                    vmax = vmin + 1e-9
                return (vmin, vmax)

            sweep_xlabel = "Seed budget (% of |V|)"
            ylim_cov = _global_ylim_for_metric("coverage")
            ylim_ntr = _global_ylim_for_metric("non_target_ratio")
            ylim_spr = _global_ylim_for_metric("total_spread")
            plot_multi_budget_metrics_panel(
                sweep_x_pct,
                algo_metrics,
                xlabel=sweep_xlabel,
                ylim_coverage=ylim_cov,
                ylim_non_target_ratio=ylim_ntr,
                ylim_total_spread=ylim_spr,
                hypergraph_stem=hypergraph_stem,
                save_path=os.path.join(figures_dir, "fig_multi_budget_sweep.png"),
            )

        # 4. 运行对比实验
        print(f"\n3. 运行算法对比实验...")

        if budget <= 0:
            print("错误: 预算为0，无法运行实验")
            sys.stdout = _orig_stdout
            _log_file.close()
            return

        results = run_comparative_experiment(hypergraph, target_nodes, budget)

        # 5. 可视化
        print(f"\n4. 生成可视化结果...")

        if 'CSG-GA' in results:
            improved_result = results['CSG-GA']
            best_seeds = improved_result['seeds']
            history = improved_result['history']

            # 4.1 收敛曲线
            plot_convergence_curve(
                history,
                save_path=os.path.join(figures_dir, "convergence_curve.png"),
                hypergraph_stem=hypergraph_stem,
            )

            # 4.2 算法性能对比柱状图
            plot_algorithm_comparison(
                results,
                save_path=os.path.join(figures_dir, "algorithm_comparison.png"),
                hypergraph_stem=hypergraph_stem,
            )
        else:
            print("警告: CSG-GA结果不存在")

        # 6. 详细结果分析
        print(f"\n5. 详细结果分析:")
        print("-" * 40)

        if 'CSG-GA' in results:
            improved_fitness = results['CSG-GA']['fitness']
            print(f"CSG-GA适应度: {improved_fitness:.4f}")
            print("\n与各基线算法对比提升率:")

            # 遍历所有算法，排除CSG-GA自身
            for algo_name, algo_res in results.items():
                if algo_name == 'CSG-GA':
                    continue
                baseline_fitness = algo_res['fitness']
                if baseline_fitness > 0:
                    improvement = (improved_fitness - baseline_fitness) / baseline_fitness * 100
                    print(f"  改进GA vs {algo_name:<15}: 提升 {improvement:>6.1f}%")
                else:
                    print(f"  改进GA vs {algo_name:<15}: 基线适应度为0，无法计算提升率")
        else:
            print("警告: CSG-GA结果不存在，无法进行对比分析")

        # 7. 保存结果
        print(f"\n6. 保存结果...")
        run_finished_at = datetime.datetime.now().isoformat(timespec="seconds")
        saved_dir = save_experiment_results(
            exp_dir=exp_dir,
            script_path=__file__,
            run_started_at=run_started_at,
            run_finished_at=run_finished_at,
            data_file=data_file,
            hypergraph_stem=hypergraph_stem,
            hypergraph=hypergraph,
            target_nodes=target_nodes,
            method_used=method_used,
            target_method_choice=target_method_choice,
            user_budget=user_budget,
            budget=budget,
            TR1=TR1,
            TR2=TR2,
            sweep_budget_pct=sweep_budget_pct,
            sweep_budgets=sweep_budgets,
            sweep_rows=sweep_rows if sweep_rows else None,
            sweep_meta_points=sweep_meta_points if sweep_meta_points else None,
            sweep_repeat_bundles=sweep_repeat_bundles if sweep_repeat_bundles else None,
            results=results,
        )
        print(f"结果已保存到: {saved_dir}")
        _write_json(os.path.join(exp_dir, "COMPLETE.json"), {
            "status": "complete", "finished_at": run_finished_at,
            "summary": "comparative_summary.csv"})

        print(f"\n实验完成！")

        sys.stdout = _orig_stdout
        _log_file.close()
    except BaseException as exc:
        import traceback
        _write_json(os.path.join(exp_dir, "INCOMPLETE.json"), {
            "status": "incomplete", "error": str(exc),
            "exception": type(exc).__name__, "traceback": traceback.format_exc()})
        raise
    finally:
        sys.stdout = _orig_stdout
        _log_file.close()


# ============================== 8. 运行配置 ==============================

def _parse_data_id(value: str):
    """Parse canonical decimal integers exactly; preserve all other ID spellings."""
    value = value.strip()
    if not value:
        raise ValueError("empty identifier")
    try:
        number = int(value)
    except ValueError:
        return value
    return number if str(number) == value else value


def _normalized_hypergraph_laplacian(hypergraph: Hypergraph):
    """The edge degrees come from H columns, so insertion order cannot misalign D_e."""
    H, node_idx, _ = build_incidence_matrix(hypergraph)
    node_degrees = np.asarray(H.sum(axis=1)).ravel()
    edge_sizes = np.asarray(H.sum(axis=0)).ravel()
    inverse_nodes = np.zeros_like(node_degrees, dtype=float)
    inverse_edges = np.zeros_like(edge_sizes, dtype=float)
    np.divide(1.0, np.sqrt(node_degrees), out=inverse_nodes, where=node_degrees > 0)
    np.divide(1.0, edge_sizes, out=inverse_edges, where=edge_sizes > 0)
    Dv = diags(inverse_nodes, format='csr')
    theta = Dv @ H @ diags(inverse_edges, format='csr') @ H.T @ Dv
    # A zero-degree vertex has a zero Laplacian row/column.
    L = diags((node_degrees > 0).astype(float), format='csr') - theta
    return ((L + L.T) * 0.5).tocsr(), node_idx


def _select_spectral_cluster_count(eigenvalues, max_clusters: int, n_nodes: int) -> int:
    """Use gap(lambda_k, lambda_(k+1)) -> k; retain the existing minimum of two communities."""
    upper = min(int(max_clusters), int(n_nodes))
    if upper <= 1:
        return upper
    gaps = np.diff(np.asarray(eigenvalues, dtype=float))[:upper]
    if not len(gaps) or not np.all(np.isfinite(gaps)):
        raise ValueError("insufficient finite eigenvalues for eigengap selection")
    tied = np.flatnonzero(np.isclose(gaps, np.max(gaps), rtol=1e-9, atol=1e-10))
    selected = int(tied[0]) + 1
    return max(2, min(selected, upper))


def _validate_ga_integer(value: Any, name: str, minimum: int = 1) -> int:
    """Reject fractional/bool sizes instead of silently truncating them."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _validate_seed_budget(hypergraph: Hypergraph, budget: int, allow_zero: bool = False) -> int:
    """A seed set contains distinct valid nodes; oversized budgets are infeasible."""
    budget = _validate_ga_integer(budget, "budget", 0 if allow_zero else 1)
    if budget > len(hypergraph.nodes):
        raise ValueError("budget must not exceed the number of graph nodes")
    return budget


def _target_neighbor_counts(hypergraph: Hypergraph, target_nodes: Set) -> Dict:
    """Equation (9): distinct target neighbours, excluding the node itself.

    This value depends on both the topology and T. Keep the result local to one
    algorithm run; never reuse NodeStruct.target_neighbors across target sets.
    """
    targets = set(target_nodes)
    counts = {}
    for node_id, node in hypergraph.nodes.items():
        neighbours = set()
        for edge_id in node.Edgeinfo_id:
            neighbours.update(targets.intersection(hypergraph.edges[edge_id].Nodeinfo_id))
        neighbours.discard(node_id)
        counts[node_id] = len(neighbours)
    return counts


def _repair_seed_individual(individual: List, hypergraph: Hypergraph,
                            target_nodes: Set, budget: int) -> List:
    """Remove invalid/duplicate genes and fill only with unused valid nodes."""
    k = _validate_seed_budget(hypergraph, budget, allow_zero=True)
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
        candidates = sorted(set(hypergraph.nodes) - seen)
        unique.extend(random.sample(candidates, needed))
    return unique


def uniform_mutation(individual: List, hypergraph: Hypergraph,
                     target_nodes: Set) -> List:
    """Uniform one-gene replacement without introducing duplicate seeds."""
    result = _repair_seed_individual(individual, hypergraph, target_nodes, len(individual))
    candidates = sorted(set(hypergraph.nodes) - set(result))
    if result and candidates:
        result[random.randrange(len(result))] = random.choice(candidates)
    return result


def run_genetic_algorithm(hypergraph: Hypergraph, target_nodes: Set,
                          budget: int, max_generations: int = None,
                          pop_size: int = None, verbose: bool = True,
                          initializer: str = "mixed", adaptive: bool = True,
                          mutation: str = "intelligent",
                          crossover_prob: float = 0.9, mutation_prob: float = 0.1,
                          tournament_size: int = 3, elite_ratio: float = 0.05) -> Tuple[List, Dict[str, Any]]:
    """Shared GA engine: every ablation uses identical selection and replacement.

    Only initializer, adaptive probabilities and mutation type are varied.
    Each generation directly retains ceil(rho*P) elites and fills the remaining
    slots with offspring. Each newly generated offspring is evaluated once.
    """
    pop_size = _validate_ga_integer(128 if pop_size is None else pop_size, "pop_size")
    max_generations = _validate_ga_integer(
        GA_MAX_GENERATIONS if max_generations is None else max_generations,
        "max_generations", 0)
    budget = _validate_seed_budget(hypergraph, budget)
    tournament_size = _validate_ga_integer(tournament_size, "tournament_size")
    targets = set(target_nodes)
    if not targets.issubset(hypergraph.nodes):
        raise ValueError("target_nodes contains nodes outside the hypergraph")
    if initializer not in ("mixed", "uniform") or mutation not in ("intelligent", "uniform"):
        raise ValueError("unsupported initializer or mutation")
    for name, value in (("crossover_prob", crossover_prob), ("mutation_prob", mutation_prob)):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be finite and in [0,1]")
    if not math.isfinite(elite_ratio) or not 0.0 < elite_ratio <= 1.0:
        raise ValueError("elite_ratio must be finite and in (0,1]")
    if initializer == "mixed":
        population = initialize_population(hypergraph, targets, budget, pop_size)
    else:
        population = [initialize_individual(hypergraph, targets, budget) for _ in range(pop_size)]
    counts = _target_neighbor_counts(hypergraph, targets) if mutation == "intelligent" else None
    fitness_values = [fitness_function(hypergraph, individual, targets) for individual in population]
    if not all(math.isfinite(value) for value in fitness_values):
        raise ValueError("fitness evaluation produced a non-finite value")
    evaluations = len(population)
    best_index = max(range(pop_size), key=lambda i: fitness_values[i])
    best_fitness = fitness_values[best_index]
    best_solution = population[best_index].copy()
    history = {name: [] for name in ("best_fitness", "avg_fitness", "convergence",
                                      "pc_values", "pm_values", "generation_time")}
    history["ga_config"] = {
        "pop_size": pop_size, "max_generations": max_generations,
        "initializer": initializer, "adaptive": bool(adaptive), "mutation": mutation,
        "elite_ratio": elite_ratio, "elite_size": int(math.ceil(elite_ratio * pop_size)),
        "replacement": "ceil_elites_plus_remaining_offspring",
        "tournament_size": tournament_size,
        "fixed_crossover_prob": crossover_prob, "fixed_mutation_prob": mutation_prob,
    }
    if verbose:
        print(f"GA: pop_size={pop_size}, max_generations={max_generations}, "
              f"initializer={initializer}, adaptive={adaptive}, mutation={mutation}")
    for generation in range(max_generations):
        started = time.time()
        # Compute the same diagnostic in every variant, including fixed-rate GA.
        convergence = compute_population_convergence(population, sample_pairs=100)
        pc, pm = adaptive_probabilities(convergence) if adaptive else (crossover_prob, mutation_prob)
        elites, elite_fitness = elite_preservation(population, fitness_values, elite_ratio)
        required = pop_size - len(elites)
        offspring = []
        if required:
            parents = tournament_selection(population, fitness_values, tournament_size)
            pair_index = 0
            while len(offspring) < required:
                parent1 = parents[pair_index % len(parents)]
                parent2 = parents[(pair_index + 1) % len(parents)]
                pair_index += 2
                if random.random() < pc:
                    children = crossover(parent1, parent2, hypergraph, targets)
                else:
                    children = (parent1.copy(), parent2.copy())
                for child in children:
                    if len(offspring) == required:
                        break
                    if random.random() < pm:
                        if mutation == "intelligent":
                            child = intelligent_mutation(child, hypergraph, targets, neighbor_counts=counts)
                        else:
                            child = uniform_mutation(child, hypergraph, targets)
                    offspring.append(child)
        offspring_fitness = [fitness_function(hypergraph, individual, targets) for individual in offspring]
        if not all(math.isfinite(value) for value in offspring_fitness):
            raise ValueError("fitness evaluation produced a non-finite value")
        evaluations += len(offspring)
        population = elites + offspring
        fitness_values = elite_fitness + offspring_fitness
        current_best = max(range(pop_size), key=lambda i: fitness_values[i])
        if fitness_values[current_best] > best_fitness:
            best_fitness = fitness_values[current_best]
            best_solution = population[current_best].copy()
        history["best_fitness"].append(best_fitness)
        history["avg_fitness"].append(float(np.mean(fitness_values)))
        history["convergence"].append(convergence)
        history["pc_values"].append(pc)
        history["pm_values"].append(pm)
        history["generation_time"].append(time.time() - started)
        if verbose and (generation + 1) % 10 == 0:
            print(f"第{generation + 1}代: 最优适应度={best_fitness:.4f}, "
                  f"平均适应度={history['avg_fitness'][-1]:.4f}")
    final_target, final_nontarget = evaluate_influence(hypergraph, best_solution, target_nodes=targets)
    final_fitness = compute_fitness(final_target, final_nontarget, len(targets),
                                    len(hypergraph.nodes) - len(targets), lam=1.0)
    history["final_target_influence"] = final_target
    history["final_nontarget_influence"] = final_nontarget
    history["final_fitness"] = final_fitness
    history["fitness_evaluations"] = evaluations
    history["final_verification_evaluations"] = 1
    return best_solution, history



if __name__ == "__main__":
    # 设置随机种子以确保可重复性
    random.seed(42)
    np.random.seed(42)

    _apply_publication_style()

    try:
        main()
    except Exception as e:
        print(f"程序运行出错: {e}")
        import traceback

        traceback.print_exc()
        raise SystemExit(1)
