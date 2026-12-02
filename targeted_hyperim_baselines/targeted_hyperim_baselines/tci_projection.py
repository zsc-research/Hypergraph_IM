"""TCI on a simple, unweighted two-section projection of a hypergraph.

This is an independent implementation of Eqs. (17)--(18) in Zhang, Wang
and Pei, "Targeted influence maximization in complex networks", Physica D
446 (2023), 133677, DOI: 10.1016/j.physd.2023.133677. The publicly available
author manuscript is https://arxiv.org/html/2202.05499v1 . This is not the
authors' source code and is not an original hypergraph TCI algorithm.

The paper uses an ordinary graph, SIR, non-target candidates in G_s, and a
non-target/target infection ratio. Here selection uses a simple two-section
projection; final evaluation uses the shared hypergraph dual-threshold
model and coverage-minus-penalty objective. Static ranking is preserved.

Explicit adaptations are (i) a non-target penalty multiplier ``lam`` and
(ii) default ``candidate_policy='all'``, allowing every common candidate.
For a vertex absent from G_s or G_c its corresponding CI term is defined
as zero. In particular, target vertices have CI_Gc = 0. The separate
``paper_non_targets`` policy retains the paper's G_s \\ T candidate rule.
"""

from collections import deque
from numbers import Integral
from time import perf_counter

try:
    from .baseline_common import finish_result, prepare_problem
except ImportError:  # Direct script/API use from this directory.
    from baseline_common import finish_result, prepare_problem


def _induced_subgraph(adjacency, vertices):
    """Keep original edges whose two endpoints both belong to vertices."""
    vertices = frozenset(vertices)
    return {
        node: frozenset(neighbor for neighbor in adjacency[node]
                        if neighbor in vertices)
        for node in vertices
    }


def _vertices_within_distance(adjacency, sources, limit):
    """Multi-source BFS, including sources even when limit is zero."""
    reached = set(sources)
    queue = deque((node, 0) for node in sources)
    while queue:
        node, distance = queue.popleft()
        if distance == limit:
            continue
        for neighbor in adjacency[node]:
            if neighbor not in reached:
                reached.add(neighbor)
                queue.append((neighbor, distance + 1))
    return frozenset(reached)


def _collective_influence(adjacency, node, radius):
    """Equation (17), on the exact shortest-distance boundary of this graph.

The zero value for a missing vertex is an explicit projection-adaptation
convention. No degrees or distances are taken from the original graph
when ``adjacency`` is an induced subgraph.
"""
    if node not in adjacency:
        return 0
    visited = {node}
    boundary = {node}
    for _ in range(radius):
        following = set()
        for current in boundary:
            following.update(adjacency[current])
        following.difference_update(visited)
        if not following:
            return 0
        visited.update(following)
        boundary = following
    return (len(adjacency[node]) - 1) * sum(
        len(adjacency[other]) - 1 for other in boundary
    )


def run_tci_projection(hypergraph, target_nodes, budget, *, L=7, ell=2,
                       lam=1.0, candidate_nodes=None, candidate_policy="all"):
    """Return the common baseline result for static TCI projection ranking.

    ``L`` is a nonnegative integer and ``ell`` is a positive integer; the
    CI boundary radius is exactly ``2 * ell - 1``. An explicit common
    candidate set is intersected with the selected policy. Under
    ``paper_non_targets`` insufficient eligible candidates raise ValueError;
    seeds are never silently filled from outside the policy. Ties use
    ascending internal node IDs for reproducibility.

    ``candidate_policy='all'`` and ``lam != 1`` extend the paper, as does
    the hypergraph projection/evaluation protocol. The common result's
    parameters record these choices rather than implying exact reproduction.
    """
    started = perf_counter()
    if isinstance(L, bool) or not isinstance(L, Integral) or L < 0:
        raise ValueError("L must be a nonnegative integer")
    if isinstance(ell, bool) or not isinstance(ell, Integral) or ell <= 0:
        raise ValueError("ell must be a positive integer")
    if candidate_policy not in ("all", "paper_non_targets"):
        raise ValueError("candidate_policy must be 'all' or 'paper_non_targets'")
    L, ell = int(L), int(ell)
    problem = prepare_problem(
        hypergraph, target_nodes, budget, lam=lam,
        candidate_nodes=candidate_nodes,
    )
    adjacency = problem.neighbors
    local_vertices = _vertices_within_distance(adjacency, problem.targets, L)
    local_graph = _induced_subgraph(adjacency, local_vertices)
    nontarget_graph = _induced_subgraph(adjacency, problem.nontargets)
    if candidate_policy == "paper_non_targets":
        candidates = tuple(node for node in problem.candidates
                           if node in local_vertices and node not in problem.targets)
    else:
        candidates = tuple(problem.candidates)
    if problem.budget > len(candidates):
        raise ValueError(
            "budget %d exceeds %d eligible TCI candidates under policy %r"
            % (problem.budget, len(candidates), candidate_policy)
        )
    preprocess_finished = perf_counter()

    radius = 2 * ell - 1
    scores = {}
    bfs_sources = 0
    if problem.budget:
        for node in candidates:
            local_ci = _collective_influence(local_graph, node, radius)
            nontarget_ci = _collective_influence(nontarget_graph, node, radius)
            scores[node] = local_ci - problem.lam * nontarget_ci
            bfs_sources += int(node in local_graph) + int(node in nontarget_graph)
        # The original method scores once. No seed deletion, degree discount,
        # or recomputation after selecting an earlier seed is introduced.
        seeds = sorted(candidates, key=lambda node: (-scores[node], node))[:problem.budget]
    else:
        seeds = []
    selection_finished = perf_counter()
    return finish_result(
        problem, seeds, started=started,
        preprocess_finished=preprocess_finished,
        selection_finished=selection_finished,
        algorithm="TCI-Projection",
        parameters={
            "L": L,
            "ell": ell,
            "ci_radius": radius,
            "lam": problem.lam,
            "candidate_policy": candidate_policy,
            "eligible_candidate_count": len(candidates),
            "projection": "simple_unweighted_two_section",
            "ranking": "static",
            "tie_break": "ascending_internal_node_id",
            "missing_vertex_ci": 0,
            "all_candidates_is_paper_extension": candidate_policy == "all",
            "lam_is_paper_extension": problem.lam != 1.0,
            "independent_reimplementation": True,
            "source_doi": "10.1016/j.physd.2023.133677",
        },
        counters={
            "ci_evaluations": 2 * len(scores),
            "bfs_sources": bfs_sources,
            "selection_rounds": int(bool(problem.budget)),
        },
        surrogate_score=sum(scores[node] for node in seeds),
    )
