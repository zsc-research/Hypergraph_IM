"""Targeted adaptation of HEDV-Greedy, independently implemented from the paper.

Reference: H. Wang, Q. Pan and J. Tang, Mathematics 12(7), 1041 (2024),
https://doi.org/10.3390/math12071041, Equation (2) and Algorithm 2.

This is NOT an official implementation or the unchanged published algorithm.
The original one-hop contact-process probabilities and greedy selection are
retained. Total expected spread is replaced with normalized target coverage
minus lambda times normalized non-target activation. Final evaluation uses the
shared deterministic threshold model through baseline_common.finish_result.

The surrogate's beta is independent of the deterministic threshold parameters.
Negative weights remove the usual monotonicity/submodularity assumptions, so
every remaining candidate is reevaluated at every round; no CELF is used.
"""

import math
from time import perf_counter

try:
    from .baseline_common import finish_result, prepare_problem
except ImportError:  # Direct script/API use from this directory.
    from baseline_common import finish_result, prepare_problem


def _validate_beta(beta):
    if isinstance(beta, (bool, str, bytes)):
        raise ValueError("beta must be a finite number in [0, 1]")
    try:
        value = float(beta)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("beta must be a finite number in [0, 1]") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("beta must be a finite number in [0, 1]")
    return value


def hedv_score(problem, seeds, beta):
    """Evaluate the signed HEDV surrogate directly, without mutating problem.

    Each seed contributes its full signed weight. Each distinct non-seed node
    i contributes w_i * (1 - product_j(1 - beta * c_ij / d_j)), where d_j is
    the SOURCE node's incident-edge count. Isolated sources contribute no
    neighbor infection probability. Seed arguments have mathematical set
    semantics; repeated seed IDs do not add extra propagation attempts.
    """
    beta = _validate_beta(beta)
    seed_set = set(seeds)
    unknown = seed_set.difference(problem.nodes)
    if unknown:
        raise ValueError("seeds contain unknown internal node IDs: %r" % sorted(unknown, key=repr))
    values = []
    for node in problem.nodes:
        if node in seed_set:
            values.append(problem.weights[node])
            continue
        residual = 1.0
        for source in sorted(seed_set):
            degree = problem.degree[source]
            if degree:
                count = problem.shared[source].get(node, 0)
                residual *= 1.0 - beta * count / degree
        values.append(problem.weights[node] * (1.0 - residual))
    return math.fsum(values)


def run_hedv_targeted(hypergraph, target_nodes, budget, *, beta=0.01,
                      lam=1.0, candidate_nodes=None):
    """Select exactly budget seeds using the targeted HEDV surrogate.

    Candidate restrictions are explicit and are validated by prepare_problem.
    Exact score ties are resolved by the smallest internal integer node ID.
    Negative marginal gains do not terminate an exact-cardinality selection.
    All graph preparation and pair-probability construction are timed.
    """
    started = perf_counter()
    beta = _validate_beta(beta)
    problem = prepare_problem(hypergraph, target_nodes, budget,
                              lam=lam, candidate_nodes=candidate_nodes)
    # q[source][recipient] is directional even though c_ij is symmetric.
    q = {}
    for source in problem.candidates:
        degree = problem.degree[source]
        q[source] = {
            recipient: beta * count / degree
            for recipient, count in sorted(problem.shared[source].items())
            if degree and recipient != source and count
        }
    residual = {node: 1.0 for node in problem.nodes}
    remaining = set(problem.candidates)
    seeds = []
    counters = {
        "marginal_evaluations": 0,
        "probability_updates": 0,
        "directed_pair_entries": sum(len(row) for row in q.values()),
    }
    preprocess_finished = perf_counter()

    for _ in range(problem.budget):
        best_node = None
        best_gain = -math.inf
        for candidate in sorted(remaining):
            # Seeding candidate changes its own probability to one; selected
            # nodes have residual zero and cannot receive additional influence.
            terms = [problem.weights[candidate] * residual[candidate]]
            terms.extend(problem.weights[node] * residual[node] * probability
                         for node, probability in q[candidate].items()
                         if residual[node] != 0.0)
            gain = math.fsum(terms)
            counters["marginal_evaluations"] += 1
            if gain > best_gain:
                best_gain, best_node = gain, candidate
        # prepare_problem enforces budget <= number of distinct candidates.
        if best_node is None:
            raise RuntimeError("no candidate remains before the requested budget is reached")
        seeds.append(best_node)
        remaining.remove(best_node)
        residual[best_node] = 0.0
        for node, probability in q[best_node].items():
            if residual[node] != 0.0:
                residual[node] *= 1.0 - probability
                counters["probability_updates"] += 1

    surrogate_score = math.fsum(problem.weights[node] * (1.0 - residual[node])
                                for node in problem.nodes)
    selection_finished = perf_counter()
    return finish_result(
        problem, seeds, started=started, preprocess_finished=preprocess_finished,
        selection_finished=selection_finished, algorithm="HEDV-Greedy-T",
        parameters={
            "beta": beta,
            "lam": problem.lam,
            "reference_doi": "10.3390/math12071041",
            "implementation": "independent targeted adaptation; not official",
            "selection_objective": "signed normalized one-hop HEDV surrogate",
            "tie_break": "smallest internal node ID",
        },
        counters=counters, surrogate_score=surrogate_score,
    )
