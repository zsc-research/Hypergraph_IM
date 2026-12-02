"""HyperIM-SS-T: a disclosed, independently implemented research adaptation.

Reference idea: Zhang et al., arXiv:2406.01911v1, Sections 4.1 and 5.
https://arxiv.org/html/2406.01911v1

This is NOT the authors' implementation, an exact reproduction of the 2025
journal article, HyperIM_BRR, or an unbiased RR estimator of the original
hypergraph dual-threshold process. It selects seeds using a pairwise stochastic
proxy; baseline_common evaluates the returned seeds with the common, original
dual-threshold simulator.

Disclosed changes: capped probabilities for the inconsistent preprint ln rule;
exact binomial draws in EVERY stratum instead of a Poisson approximation; a
fixed number of RR roots separately in T and V\\T; signed coverage with exhaustive
candidate comparison each round. There is no CELF, adaptive RR stopping rule,
or inherited approximation guarantee. No GPL source code is copied or ported.
"""

from collections import defaultdict, deque
import math
from numbers import Integral
from time import perf_counter

import numpy as np

try:
    from .baseline_common import prepare_problem, finish_result
except ImportError:  # Direct script/API use from this directory.
    from baseline_common import prepare_problem, finish_result


PROBABILITY_MODES = ("paper_ln_capped", "shared_wc")


def build_sampling_layers(shared, probability_mode="paper_ln_capped"):
    """Return reverse-neighbour strata and the number of capped strata.

    ``shared[v][u]`` counts hyperedges containing both u and v. Strata are
    ordered by DESCENDING count, so i=1 is the strongest stratum. Each returned
    layer is ``(tuple_of_nodes, per_node_probability)``.

    paper_ln_capped: p(u->v)=min(1, 1/(i*ln(l_v+1)*|L_i(v)|)).
    shared_wc:      p(u->v)=c_uv / sum_j c_jv.

    The latter is a different, normalized proxy definition, provided only for
    sensitivity analysis. Isolated nodes have no strata and require no draws.
    """
    if probability_mode not in PROBABILITY_MODES:
        raise ValueError("probability_mode must be paper_ln_capped or shared_wc")
    layers = {}
    clipped_layers = 0
    universe = set(shared)
    for node in sorted(shared):
        by_count = defaultdict(list)
        for neighbour, count in shared[node].items():
            if neighbour not in universe or neighbour == node:
                raise ValueError("shared neighbours must be known distinct nodes")
            if isinstance(count, bool) or not isinstance(count, Integral) or count <= 0:
                raise ValueError("shared-edge counts must be positive integers")
            by_count[int(count)].append(neighbour)
        ordered_counts = sorted(by_count, reverse=True)
        total_shared = sum(count * len(by_count[count]) for count in ordered_counts)
        node_layers = []
        for layer_index, count in enumerate(ordered_counts, start=1):
            members = tuple(sorted(by_count[count]))
            if probability_mode == "paper_ln_capped":
                raw_probability = 1.0 / (layer_index * math.log(len(ordered_counts) + 1) * len(members))
                if raw_probability > 1.0:
                    clipped_layers += 1
                probability = min(1.0, raw_probability)
            else:
                probability = count / total_shared
            node_layers.append((members, probability))
        layers[node] = tuple(node_layers)
    return layers, clipped_layers


def sample_rr(root, sampling_layers, rng, *, counters=None):
    """Draw one RR set by reverse BFS in the specified pairwise IC proxy.

    Within a stratum of m nodes, H~Binomial(m,p), followed by a uniform H-subset,
    is exactly equivalent to m independent Bernoulli(p) live-edge decisions.
    Incoming edges to a destination are sampled only when it is first popped.
    The root is always included, including when it is isolated.

    ``rng`` is a numpy.random.Generator. Zero/one probabilities are accepted.
    Optional counters are incremented in place for the calling experiment.
    """
    if root not in sampling_layers:
        raise ValueError("RR root is not present in sampling_layers")
    visited = {root}
    queue = deque([root])
    while queue:
        destination = queue.popleft()
        if counters is not None:
            counters["rr_bfs_nodes"] = counters.get("rr_bfs_nodes", 0) + 1
        for members, probability in sampling_layers[destination]:
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError("stratum probabilities must be finite and in [0,1]")
            count = int(rng.binomial(len(members), probability))
            if counters is not None:
                counters["rr_binomial_draws"] = counters.get("rr_binomial_draws", 0) + 1
            if count == 0:
                continue
            indices = range(len(members)) if count == len(members) else rng.choice(
                len(members), size=count, replace=False)
            for index in indices:
                predecessor = members[int(index)]
                if predecessor not in sampling_layers:
                    raise ValueError("stratum contains an unknown node")
                if predecessor not in visited:
                    visited.add(predecessor)
                    queue.append(predecessor)
    return frozenset(visited)


def greedy_signed_rr(rr_sets, rr_weights, candidates, budget):
    """Select exactly budget nodes by signed marginal RR coverage.

    Every round compares ALL remaining candidates. Covered RR sets are removed
    from all candidate gains by an exact incidence update: a negative RR weight
    can make a remaining candidate's gain INCREASE. Consequently, the ordinary
    nonnegative-coverage CELF stale-upper-bound shortcut is not valid here.

    Ties follow the supplied candidate order. Negative gains do not trigger an
    early stop. Returns (seeds, covered_weight, selected_marginal_gains).
    """
    candidates = tuple(candidates)
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidates must not contain duplicates")
    if isinstance(budget, bool) or not isinstance(budget, Integral) or not 0 <= budget <= len(candidates):
        raise ValueError("budget must be an integer between zero and candidate count")
    sets = tuple(frozenset(rr) for rr in rr_sets)
    weights = tuple(float(weight) for weight in rr_weights)
    if len(sets) != len(weights):
        raise ValueError("rr_sets and rr_weights must have equal length")
    if not all(math.isfinite(weight) for weight in weights):
        raise ValueError("RR weights must be finite")
    incidence = {node: [] for node in candidates}
    for index, rr in enumerate(sets):
        for node in rr:
            if node in incidence:
                incidence[node].append(index)
    # Every finite binary float is an integer divided by a power of two.
    # Accumulate in common integer units so removing covered RR sets is exact.
    # Repeated float subtraction can otherwise leave a positive phantom gain
    # (e.g. sum([.1] * 3) - .1 - .1 - .1), changing subsequent seed choices.
    # This preserves incremental O(total RR memberships) updates and handles
    # signed weights without cancellation-dependent tie breaking.
    ratios = [weight.as_integer_ratio() for weight in weights]
    denominator = max((den for _, den in ratios), default=1)
    integer_weights = [num * (denominator // den) for num, den in ratios]
    gains = {node: sum(integer_weights[index] for index in incidence[node]) for node in candidates}
    remaining = set(candidates)
    covered = [False] * len(sets)
    seeds = []
    selected_gains = []
    for _ in range(int(budget)):
        # Scanning the fixed order makes tie resolution reproducible.
        chosen = max((node for node in candidates if node in remaining), key=lambda node: gains[node])
        seeds.append(chosen)
        remaining.remove(chosen)
        newly_covered = [index for index in incidence[chosen] if not covered[index]]
        selected_gains.append(math.fsum(weights[index] for index in newly_covered))
        for index in newly_covered:
            covered[index] = True
            for node in sets[index]:
                if node in remaining:
                    gains[node] -= integer_weights[index]
    score = math.fsum(weight for weight, is_covered in zip(weights, covered) if is_covered)
    return seeds, score, selected_gains


def run_hyperim_targeted(hg, T, k, *, rr_per_group=2000, seed=42, lam=1.0,
                        candidate_nodes=None, probability_mode="paper_ln_capped"):
    """Run the explicitly adapted HyperIM-SS-T and report true common metrics."""
    started = perf_counter()
    if isinstance(rr_per_group, bool) or not isinstance(rr_per_group, Integral) or rr_per_group <= 0:
        raise ValueError("rr_per_group must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if probability_mode not in PROBABILITY_MODES:
        raise ValueError("probability_mode must be paper_ln_capped or shared_wc")
    problem = prepare_problem(hg, T, k, lam=lam, candidate_nodes=candidate_nodes)
    layers, clipped_layers = build_sampling_layers(problem.shared, probability_mode)
    preprocess_finished = perf_counter()
    rng = np.random.default_rng(int(seed))
    count = int(rr_per_group)
    counters = {
        "clipped_probability_layers": clipped_layers,
        "sampled_rr_sets": 0,
        "target_rr_sets": 0,
        "nontarget_rr_sets": 0,
        "rr_memberships": 0,
        "rr_binomial_draws": 0,
        "rr_bfs_nodes": 0,
        "candidate_gain_comparisons": 0,
    }
    rr_sets = []
    rr_weights = []
    if problem.budget:
        for group, weight, counter in ((tuple(sorted(problem.targets)), 1.0 / count, "target_rr_sets"),
                                        (tuple(sorted(problem.nontargets)), -problem.lam / count, "nontarget_rr_sets")):
            for _ in range(count):
                root = group[int(rng.integers(len(group)))]
                rr = sample_rr(root, layers, rng, counters=counters)
                rr_sets.append(rr)
                rr_weights.append(weight)
                counters[counter] += 1
                counters["sampled_rr_sets"] += 1
                counters["rr_memberships"] += len(rr)
    seeds, proxy_score, marginal_gains = greedy_signed_rr(rr_sets, rr_weights, problem.candidates, problem.budget)
    counters["candidate_gain_comparisons"] = sum(len(problem.candidates) - step for step in range(problem.budget))
    selection_finished = perf_counter()
    parameters = {
        "rr_per_group": count,
        "seed": int(seed),
        "lambda": problem.lam,
        "probability_mode": probability_mode,
        "probability_definition": (
            "min(1, 1/(i*ln(l_v+1)*|L_i(v)|)); i=1 for highest shared-edge count"
            if probability_mode == "paper_ln_capped" else "c_uv/sum_j(c_jv)"),
        "sampling": "exact_binomial_count_then_uniform_subset_without_replacement",
        "root_sampling": "independent_uniform_roots_with_replacement_within_each_group",
        "target_rr_weight": 1.0 / count,
        "nontarget_rr_weight": -problem.lam / count,
        "selection": "signed_coverage_greedy_all_candidates_each_round",
        "selected_surrogate_marginal_gains": marginal_gains,
        "fixed_budget_completion": True,
        "rr_stopping": "fixed_count_no_BRR",
        "approximation_guarantee": None,
        "reference": "https://arxiv.org/html/2406.01911v1",
        "reproduction_status": "research_targeted_adaptation_not_official_or_exact_journal_reproduction",
        "proxy_model": "pairwise_independent_cascade_on_cooccurrence_projection",
        "dual_threshold_rr_unbiasedness_claim": False,
    }
    return finish_result(problem, seeds, started=started,
                         preprocess_finished=preprocess_finished,
                         selection_finished=selection_finished, algorithm="HyperIM-SS-T",
                         parameters=parameters, counters=counters, surrogate_score=proxy_score)
