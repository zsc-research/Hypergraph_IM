"""Shared validation, sparse hypergraph views and a common true evaluator.

All node IDs passed to algorithm APIs are INTERNAL IDs of the bundled repaired
Hypergraph class. Proxy models used for selecting seeds are not the evaluation
model: every reported fitness is re-evaluated by the same dual-threshold closure.
"""
from collections import defaultdict
from dataclasses import dataclass
import math
from numbers import Integral, Real
from time import perf_counter
try:
    from . import HyperGraph_IM_ImprovedGA as core
except ImportError:  # Direct script/API use from this directory.
    import HyperGraph_IM_ImprovedGA as core


@dataclass
class Problem:
    hg: object
    nodes: tuple
    targets: frozenset
    nontargets: frozenset
    candidates: tuple
    budget: int
    lam: float
    weights: dict
    neighbors: dict
    shared: dict
    degree: dict
    pair_updates: int


def validate_problem(hypergraph, target_nodes, budget, lam=1.0, candidate_nodes=None):
    nodes = tuple(sorted(hypergraph.nodes))
    universe = frozenset(nodes)
    targets = frozenset(target_nodes)
    if not targets or not targets < universe:
        raise ValueError('targets must be a nonempty proper subset of the graph')
    if isinstance(lam, bool) or not isinstance(lam, Real) or not math.isfinite(float(lam)) or lam < 0:
        raise ValueError('lam must be finite and nonnegative')
    candidates = universe if candidate_nodes is None else frozenset(candidate_nodes)
    if not candidates <= universe:
        raise ValueError('candidate_nodes contains unknown internal node IDs')
    if isinstance(budget, bool) or not isinstance(budget, Integral) or not 0 <= budget <= len(candidates):
        raise ValueError('budget must be an integer between zero and candidate count')
    return nodes, targets, tuple(sorted(candidates))


def prepare_problem(hypergraph, target_nodes, budget, lam=1.0, candidate_nodes=None):
    nodes, targets, candidates = validate_problem(hypergraph, target_nodes, budget, lam, candidate_nodes)
    shared = {v: defaultdict(int) for v in nodes}
    degree = {v: 0 for v in nodes}
    universe = frozenset(nodes)
    pair_updates = 0
    for edge in hypergraph.edges.values():
        members = tuple(edge.Nodeinfo_id)
        if len(members) != len(set(members)) or not set(members) <= universe:
            raise ValueError('invalid or repeated hyperedge members')
        for v in members:
            degree[v] += 1
        for pos, u in enumerate(members):
            for v in members[pos + 1:]:
                shared[u][v] += 1
                shared[v][u] += 1
                pair_updates += 1
    nontargets = frozenset(nodes) - targets
    weights = {v: (1.0 / len(targets) if v in targets else -float(lam) / len(nontargets)) for v in nodes}
    return Problem(hypergraph, nodes, targets, nontargets, candidates, int(budget), float(lam),
                   weights, {v: frozenset(shared[v]) for v in nodes},
                   {v: dict(shared[v]) for v in nodes}, degree, pair_updates)


def evaluate_seeds(hypergraph, targets, seeds, lam=1.0):
    ti, ni = core.evaluate_influence(hypergraph, seeds, set(targets))
    nt, nn = len(targets), len(hypergraph.nodes) - len(targets)
    return {'fitness': ti / nt - lam * ni / nn,
            'target_coverage': ti / nt, 'non_target_ratio': ni / nn,
            'nontarget_suppression': 1 - ni / nn,
            'target_influence': ti, 'nontarget_influence': ni,
            'total_spread': (ti + ni) / (nt + nn)}


def finish_result(problem, seeds, *, started, preprocess_finished, selection_finished,
                  algorithm, parameters, counters, surrogate_score=None):
    seeds = list(seeds)
    if len(seeds) != problem.budget or len(set(seeds)) != len(seeds) or not set(seeds) <= set(problem.candidates):
        raise ValueError('algorithm returned invalid, duplicate or wrong-budget seeds')
    metrics = evaluate_seeds(problem.hg, problem.targets, seeds, problem.lam)
    finished = perf_counter()
    if surrogate_score is not None and not math.isfinite(float(surrogate_score)):
        raise ValueError('non-finite proxy score')
    counts = dict(counters)
    counts.setdefault('preprocess_pair_updates', problem.pair_updates)
    counts.setdefault('optimization_diffusion_evaluations', 0)
    counts['final_diffusion_evaluations'] = 1
    return dict(metrics, algorithm=algorithm, seeds=seeds, ok=True,
                time=finished-started, runtime_sec=finished-started,
                preprocess_sec=preprocess_finished-started,
                selection_sec=selection_finished-preprocess_finished,
                evaluation_sec=finished-selection_finished,
                parameters=dict(parameters), counters=counts,
                surrogate_score=surrogate_score,
                evaluation_model='original_hypergraph_dual_threshold',
                implementation='independent_reimplementation_with_disclosed_adaptation')
