"""Sequential isolated-process benchmark for the three adapted baselines and GA.

Runtime includes algorithm-specific preprocessing, selection and final common
evaluation. File loading, target construction, imports and process startup are
reported/excluded separately. Each measured run gets a fresh process.
"""
import argparse
import contextlib
import csv
import datetime
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import time
import traceback

for _thread_variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_thread_variable] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')
HERE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(HERE / 'test_outputs' / 'mpl_cache'))


def peak_rss_mib():
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        info = Counters()
        info.cb = ctypes.sizeof(info)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        api = ctypes.windll.psapi.GetProcessMemoryInfo
        api.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not api(kernel.GetCurrentProcess(), ctypes.byref(info), info.cb):
            raise ctypes.WinError()
        return info.PeakWorkingSetSize / (1024.0 ** 2)
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024.0 ** 2 if sys.platform == 'darwin' else 1024.0)


def _run_csg(core, graph, targets, budget, parameters):
    from baseline_common import evaluate_seeds, validate_problem
    if parameters['lam'] != 1.0:
        raise ValueError('the bundled CSG-GA fixes lambda=1; use --lam 1 for a common comparison')
    started = time.perf_counter()
    validate_problem(graph, targets, budget)
    pre = time.perf_counter()
    if budget:
        seeds, history = core.improved_genetic_algorithm(graph, targets, budget,
            max_generations=parameters['ga_generations'], pop_size=parameters['ga_population'], verbose=False)
    else:
        seeds, history = [], {'fitness_evaluations': 0, 'final_verification_evaluations': 0}
    selected = time.perf_counter()
    metrics = evaluate_seeds(graph, targets, seeds)
    finished = time.perf_counter()
    return dict(metrics, seeds=seeds, ok=True, algorithm='CSG-GA',
        time=finished-started, runtime_sec=finished-started, preprocess_sec=pre-started,
        selection_sec=selected-pre, evaluation_sec=finished-selected,
        counters={'optimization_diffusion_evaluations': history['fitness_evaluations'],
                  'internal_verification_diffusion_evaluations': history.get('final_verification_evaluations', 0),
                  'final_diffusion_evaluations': 1},
        parameters={'pop_size': parameters['ga_population'], 'max_generations': parameters['ga_generations'], 'lam': 1.0},
        history=history, surrogate_score=None, evaluation_model='original_hypergraph_dual_threshold',
        implementation='bundled_previously_repaired_CSG_GA')


def _run_exact_greedy(core, graph, targets, budget, parameters):
    from baseline_common import evaluate_seeds, validate_problem
    started = time.perf_counter()
    _, _, candidates = validate_problem(graph, targets, budget, parameters['lam'])
    pre = time.perf_counter()
    seeds, evaluations = [], 0
    remaining = list(candidates)
    for _ in range(budget):
        best, best_value = None, -math.inf
        for node in remaining:
            value = evaluate_seeds(graph, targets, seeds + [node], parameters['lam'])['fitness']
            evaluations += 1
            if value > best_value:
                best, best_value = node, value
        seeds.append(best)
        remaining.remove(best)
    selected = time.perf_counter()
    metrics = evaluate_seeds(graph, targets, seeds, parameters['lam'])
    finished = time.perf_counter()
    return dict(metrics, seeds=seeds, ok=True, algorithm='Exact-Target-Greedy',
        time=finished-started, runtime_sec=finished-started, preprocess_sec=pre-started,
        selection_sec=selected-pre, evaluation_sec=finished-selected,
        counters={'optimization_diffusion_evaluations': evaluations, 'final_diffusion_evaluations': 1},
        parameters={'lam': parameters['lam'], 'lazy_evaluation': False}, surrogate_score=None,
        evaluation_model='original_hypergraph_dual_threshold', implementation='additional_exact_objective_greedy_reference')


def _worker(send, task):
    try:
        import numpy as np
        import HyperGraph_IM_ImprovedGA as core
        from hedv_targeted import run_hedv_targeted
        from hyperim_targeted import run_hyperim_targeted
        from tci_projection import run_tci_projection
        from threadpoolctl import threadpool_limits, threadpool_info
        thread_limit = threadpool_limits(limits=1)
        p = task['parameters']
        random.seed(task['seed'])
        np.random.seed(task['seed'] % (2 ** 32))
        begin = time.perf_counter()
        graph = core.load_hypergraph_from_file(task['data'])
        graph.compute_thresholds(p['tr1'], p['tr2'])
        targets = {graph.get_internal_id(v) for v in task['target_original_ids']}
        loading_sec = time.perf_counter() - begin
        rss_before = peak_rss_mib()
        capture = io.StringIO()
        with contextlib.redirect_stdout(capture):
            if task['algorithm'] == 'HEDV-Greedy-T':
                result = run_hedv_targeted(graph, targets, task['budget'], beta=p['beta'], lam=p['lam'])
            elif task['algorithm'] == 'HyperIM-SS-T':
                result = run_hyperim_targeted(graph, targets, task['budget'], rr_per_group=p['rr_per_group'],
                    seed=task['seed'], lam=p['lam'], probability_mode=p['probability_mode'])
            elif task['algorithm'] == 'TCI-Projection':
                result = run_tci_projection(graph, targets, task['budget'], L=p['tci_L'], ell=p['tci_ell'], lam=p['lam'])
            elif task['algorithm'] == 'CSG-GA':
                result = _run_csg(core, graph, targets, task['budget'], p)
            elif task['algorithm'] == 'Exact-Target-Greedy':
                result = _run_exact_greedy(core, graph, targets, task['budget'], p)
            else:
                raise ValueError('unknown algorithm')
        rss_after = peak_rss_mib()
        result.update(budget=task['budget'], repeat=task['repeat'], random_seed=task['seed'],
                      data_loading_sec=loading_sec, peak_process_rss_mib=rss_after,
                      peak_rss_before_algorithm_mib=rss_before,
                      peak_rss_increase_mib=max(0.0, rss_after-rss_before),
                      seed_original_ids=[graph.get_original_id(v) for v in result['seeds']])
        result['numerical_threadpools'] = [{key: pool.get(key) for key in ('internal_api', 'num_threads', 'prefix')}
                                         for pool in threadpool_info()]
        result['algorithm'] = task['algorithm']
        if capture.getvalue():
            result['algorithm_log'] = capture.getvalue()
        send.send(result)
    except BaseException as exc:
        send.send({'ok': False, 'algorithm': task['algorithm'], 'budget': task['budget'],
                   'repeat': task['repeat'], 'random_seed': task['seed'],
                   'error': '{}: {}'.format(type(exc).__name__, exc), 'traceback': traceback.format_exc()})
    finally:
        send.close()


def isolated_run(task, timeout_sec):
    receive, send, process = None, None, None
    process_started = False
    started = time.perf_counter()
    try:
        ctx = mp.get_context('spawn')
        receive, send = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_worker, args=(send, task))
        process.start()
        process_started = True
        send.close()
        while not receive.poll(.05):
            if not process.is_alive():
                # The child can send its final result and exit between poll()
                # and is_alive(); check the pipe once more before failing.
                if receive.poll():
                    break
                raise RuntimeError('worker exited without returning a result: {}'.format(process.exitcode))
            if timeout_sec and time.perf_counter()-started > timeout_sec:
                process.terminate()
                raise TimeoutError('algorithm exceeded per-run timeout')
        result = receive.recv()
        process.join(10)
        if process.is_alive():
            process.terminate()
            raise RuntimeError('worker did not exit after returning its result')
        if process.exitcode != 0:
            raise RuntimeError('worker exited with nonzero status after returning a result: {}'.format(process.exitcode))
        result['process_wall_sec'] = time.perf_counter()-started
        return result
    except Exception as exc:
        return {'ok': False, 'algorithm': task['algorithm'], 'budget': task['budget'],
                'repeat': task['repeat'], 'random_seed': task['seed'], 'error': str(exc)}
    finally:
        if process_started:
            if process.is_alive():
                process.terminate()
            process.join()
        if receive is not None:
            receive.close()
        if send is not None:
            send.close()


METRICS = ('fitness', 'target_coverage', 'non_target_ratio', 'nontarget_suppression',
           'total_spread', 'runtime_sec', 'preprocess_sec', 'selection_sec', 'evaluation_sec',
           'peak_process_rss_mib', 'peak_rss_increase_mib')


def summarize(rows, algorithms, budgets, repeats):
    summary = []
    for budget in budgets:
        for algorithm in algorithms:
            group = [r for r in rows if r['algorithm'] == algorithm and r['budget'] == budget]
            if len(group) != repeats or any(not r.get('ok') for r in group):
                raise RuntimeError('incomplete repeat group: {} k={}'.format(algorithm, budget))
            if sorted(r['repeat'] for r in group) != list(range(repeats)):
                raise RuntimeError('missing or duplicate repeat indices')
            entry = {'algorithm': algorithm, 'budget': budget, 'successful_runs': repeats}
            for key in METRICS:
                values = [float(r[key]) for r in group]
                if not all(math.isfinite(v) for v in values):
                    raise ValueError('nonfinite metric: ' + key)
                entry[key + '_mean'] = statistics.mean(values)
                entry[key + '_sample_std'] = statistics.stdev(values) if len(values) > 1 else None
                entry[key + '_median'] = statistics.median(values)
            summary.append(entry)
    return summary


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def make_plots(out, summary, algorithms, budgets):
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'DejaVu Sans'
    panels = [('fitness', 'True dual-threshold fitness'), ('target_coverage', 'Target coverage'),
              ('non_target_ratio', 'Non-target activation'), ('runtime_sec', 'Total algorithm time (s)'),
              ('peak_process_rss_mib', 'Fresh process peak RSS (MiB)')]
    for metric, ylabel in panels:
        fig, ax = plt.subplots(figsize=(6.5, 4.1))
        for name in algorithms:
            vals = [next(r for r in summary if r['budget'] == k and r['algorithm'] == name) for k in budgets]
            deviations = [r[metric+'_sample_std'] for r in vals]
            ax.errorbar(budgets, [r[metric+'_mean'] for r in vals],
                        yerr=deviations if all(v is not None for v in deviations) else None,
                        marker='o', capsize=3, label=name)
        ax.set_xlabel('Seed budget k (actual)')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / (metric+'.png'), dpi=180)
        fig.savefig(out / (metric+'.pdf'))
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--targets-json', type=Path, help='JSON list of original IDs, or object with original_ids')
    parser.add_argument('--target-method', choices=['top-degree', 'spectral'], default='top-degree')
    parser.add_argument('--budgets', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--algorithms', nargs='+', default=['HEDV-Greedy-T', 'HyperIM-SS-T', 'TCI-Projection', 'CSG-GA'],
                        choices=['HEDV-Greedy-T', 'HyperIM-SS-T', 'TCI-Projection', 'CSG-GA', 'Exact-Target-Greedy'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tr1', type=float, default=.5)
    parser.add_argument('--tr2', type=float, default=.5)
    parser.add_argument('--lam', type=float, default=1.)
    parser.add_argument('--beta', type=float, default=.01)
    parser.add_argument('--rr-per-group', type=int, default=2000)
    parser.add_argument('--probability-mode', choices=['paper_ln_capped', 'shared_wc'], default='paper_ln_capped')
    parser.add_argument('--tci-L', dest='tci_L', type=int, default=7)
    parser.add_argument('--tci-ell', dest='tci_ell', type=int, default=2)
    parser.add_argument('--ga-population', type=int, default=128)
    parser.add_argument('--ga-generations', type=int, default=200)
    parser.add_argument('--timeout-sec', type=float, default=0., help='zero disables per-run timeout')
    parser.add_argument('--out', type=Path, help='New directory; existing directory is rejected')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args(argv)
    if args.repeats < 1 or len(set(args.budgets)) != len(args.budgets) or len(set(args.algorithms)) != len(args.algorithms):
        parser.error('positive repeats and unique budgets/algorithms are required')
    if args.timeout_sec < 0 or not math.isfinite(args.timeout_sec):
        parser.error('timeout must be finite and nonnegative')
    if 'CSG-GA' in args.algorithms and args.lam != 1:
        parser.error('CSG-GA comparison requires --lam 1')
    if args.seed < 0 or not math.isfinite(args.beta) or not 0 <= args.beta <= 1:
        parser.error('seed must be nonnegative and beta must be in [0,1]')
    if args.rr_per_group < 1 or args.tci_L < 0 or args.tci_ell < 1 or args.ga_population < 1 or args.ga_generations < 0:
        parser.error('invalid RR, TCI or GA parameters')
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = (args.out or HERE / 'benchmark_results' / stamp).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'input').mkdir()
    snapshot = out/'input'/('graph'+args.data.suffix.lower())
    snapshot.write_bytes(args.data.read_bytes())
    import HyperGraph_IM_ImprovedGA as core
    from baseline_common import validate_problem
    graph = core.load_hypergraph_from_file(str(snapshot))
    graph.compute_thresholds(args.tr1, args.tr2)
    if args.targets_json:
        originals = json.loads(args.targets_json.read_text(encoding='utf-8-sig'))
        if isinstance(originals, dict):
            originals = originals['original_ids']
        if not isinstance(originals, list):
            parser.error('target JSON must be a list or original_ids list')
        targets = {graph.get_internal_id(v) for v in originals}
    else:
        function = core.define_target_top_hyperdegree if args.target_method == 'top-degree' else core.define_target_simple
        targets, _ = function(graph)
    for k in args.budgets:
        validate_problem(graph, targets, k, args.lam)
    originals = [graph.get_original_id(v) for v in sorted(targets)]
    parameters = {key: getattr(args, key) for key in ('tr1', 'tr2', 'lam', 'beta', 'rr_per_group',
                    'probability_mode', 'tci_L', 'tci_ell', 'ga_population', 'ga_generations')}
    import importlib.metadata
    config = {'data': str(args.data.resolve()), 'data_snapshot': str(snapshot), 'data_sha256': hashlib.sha256(snapshot.read_bytes()).hexdigest(),
              'target_original_ids': originals, 'target_method': 'explicit' if args.targets_json else args.target_method,
              'candidate_policy': 'all_graph_nodes_for_every_algorithm', 'budgets': args.budgets,
              'repeats': args.repeats, 'algorithms': args.algorithms, 'parameters': parameters,
              'n_nodes': len(graph.nodes), 'n_edges': len(graph.edges),
              'n_incidences': sum(len(e.Nodeinfo_id) for e in graph.edges.values()),
              'python': sys.version, 'platform': platform.platform(), 'processor': platform.processor(),
              'cpu_count': os.cpu_count(), 'numerical_threads': 1,
              'versions': {name: importlib.metadata.version(name) for name in ('numpy','scipy','scikit-learn','networkx','matplotlib')},
              'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')},
              'runtime_definition': 'algorithm preprocessing + selection + common evaluation; excludes loading/import/spawn/plotting',
              'rss_definition': 'OS whole-process high-water RSS including imports/data; increase is high-water difference, not exact allocation',
              'is_paper_reproduction': False}
    write_json(out/'experiment_config.json', config)
    write_json(out/'targets.json', {'original_ids': originals})
    tasks = [{'algorithm': name, 'budget': k, 'repeat': repeat, 'seed': args.seed+repeat,
              'data': str(snapshot), 'target_original_ids': originals, 'parameters': parameters}
             for k in args.budgets for name in args.algorithms for repeat in range(args.repeats)]
    random.Random(args.seed).shuffle(tasks)
    rows = []
    for i, task in enumerate(tasks, 1):
        result = isolated_run(task, args.timeout_sec)
        rows.append(result)
        with (out/'runs.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n')
        print('{}/{} {} k={} repeat={} {}'.format(i, len(tasks), task['algorithm'], task['budget'], task['repeat'], 'OK' if result['ok'] else 'FAILED'), flush=True)
        if not result['ok']:
            write_json(out/'INCOMPLETE.json', {'status': 'incomplete', 'failed_run': result})
            print('Incomplete experiment; no summary published:', out, file=sys.stderr)
            return 1
    summary = summarize(rows, args.algorithms, args.budgets, args.repeats)
    write_json(out/'summary.json', summary)
    with (out/'summary.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    counter_names = sorted({key for row in rows for key in row['counters']})
    with (out/'operation_counts.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        fields = ['algorithm', 'budget', 'repeat', 'random_seed']+counter_names
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict({key: row[key] for key in fields[:4]}, **row['counters']))
    if not args.no_plots:
        make_plots(out, summary, args.algorithms, args.budgets)
    write_json(out/'COMPLETE.json', {'status': 'complete', 'runs': len(rows)})
    print('Complete:', out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
