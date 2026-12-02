"""Strict experiment validation and portable result directories (Python 3.8+)."""
import datetime
import json
import math
import os
from pathlib import Path
import re
import uuid


def percentage_seed_budget(node_count, percentage):
    """Convert a percentage of V consistently in main and ablation experiments."""
    if not isinstance(node_count, int) or isinstance(node_count, bool) or node_count < 1:
        raise ValueError("node_count must be a positive integer")
    if isinstance(percentage, bool):
        raise ValueError("percentage budget must be finite and in (0, 100]")
    try:
        value = float(percentage)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("percentage budget must be finite and in (0, 100]") from exc
    if not math.isfinite(value) or not 0 < value <= 100:
        raise ValueError("percentage budget must be finite and in (0, 100]")
    return max(1, round(node_count * value / 100.0))


class ExperimentRunError(RuntimeError):
    """An incomplete repeat group must never be converted into numerical results."""

    def __init__(self, algorithm, runs, expected, issues):
        self.run_results = runs
        self.num_requested = expected
        self.num_success = sum(row.get("ok") is True for row in runs)
        self.num_failed = sum(row.get("ok") is not True for row in runs)
        self.diagnostics_path = None
        payload = {
            "algorithm": algorithm, "status": "incomplete",
            "num_requested": expected, "num_success": self.num_success,
            "num_failed": self.num_failed, "issues": issues, "runs": runs,
        }
        try:
            root = Path(os.environ.get("HG_IM_ERROR_DIR", str(Path.cwd() / "experiment_errors")))
            root.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[^\w.-]+", "_", str(algorithm))[:80]
            path = root / (safe_name + "_" + uuid.uuid4().hex[:12] + ".json")
            path.write_text(json.dumps(_json_safe(payload), ensure_ascii=False,
                                       indent=2, allow_nan=False), encoding="utf-8")
            self.diagnostics_path = str(path.resolve())
        except (OSError, TypeError, ValueError) as exc:
            issues = list(issues) + ["Could not write failure diagnostics: " + str(exc)]
        message = ("{}: incomplete experiment (requested {}, successful {}, failed {}). "
                   "No numerical summary was produced. {}".format(
                       algorithm, expected, self.num_success, self.num_failed, "; ".join(issues)))
        if self.diagnostics_path:
            message += " Diagnostics: " + self.diagnostics_path
        super().__init__(message)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return repr(value)


def require_successful_runs(runs, expected, algorithm, numeric_fields=(), require_history=False,
                            *, expected_budget=None, allowed_nodes=None):
    """Validate a complete repeat group; preserve failures in a JSON diagnostic.

    No retries, exclusions, zero substitution or partial means are performed.
    Callers can rerun the failed experiment after fixing the reported problem.
    """
    if not isinstance(expected, int) or isinstance(expected, bool) or expected < 1:
        raise ValueError("expected repeats must be a positive integer")
    if expected_budget is not None and (
            not isinstance(expected_budget, int) or isinstance(expected_budget, bool)
            or expected_budget < 1):
        raise ValueError("expected_budget must be a positive integer")
    allowed_nodes = None if allowed_nodes is None else set(allowed_nodes)
    normalized, issues, seen = [], [], set()
    for position, source in enumerate(runs):
        row = dict(source) if isinstance(source, dict) else {"ok": False, "error": "Invalid worker result"}
        idx = row.get("index", row.get("run_index", position))
        row["index"] = idx
        row_issues = []
        if not isinstance(idx, int) or isinstance(idx, bool) or idx not in range(expected):
            row_issues.append("invalid repeat index")
        elif idx in seen:
            row_issues.append("duplicate repeat index")
        else:
            seen.add(idx)
        if row.get("ok") is not True:
            row_issues.append(str(row.get("error") or "worker failed"))
        else:
            seeds = row.get("seeds")
            try:
                valid_seeds = (isinstance(seeds, (list, tuple)) and bool(seeds)
                               and len(set(seeds)) == len(seeds))
            except TypeError:
                valid_seeds = False
            if not valid_seeds:
                row_issues.append("missing or duplicate seed nodes")
            elif expected_budget is not None and len(seeds) != expected_budget:
                row_issues.append("seed count {} differs from budget {}".format(len(seeds), expected_budget))
            if valid_seeds and allowed_nodes is not None and not set(seeds).issubset(allowed_nodes):
                row_issues.append("seed nodes outside the hypergraph")
            for field in numeric_fields:
                try:
                    valid = row.get(field) is not None and math.isfinite(float(row[field]))
                except (TypeError, ValueError, OverflowError):
                    valid = False
                if not valid:
                    row_issues.append("missing/non-finite " + field)
            if require_history:
                history = row.get("history")
                if not isinstance(history, dict) or "best_fitness" not in history or "avg_fitness" not in history:
                    row_issues.append("missing convergence history")
                else:
                    try:
                        best, avg = history["best_fitness"], history["avg_fitness"]
                        valid = len(best) == len(avg) and all(math.isfinite(float(v)) for v in list(best) + list(avg))
                    except (TypeError, ValueError, OverflowError):
                        valid = False
                    if not valid:
                        row_issues.append("invalid convergence history")
        if row_issues:
            row["ok"] = False
            row["error"] = "; ".join(row_issues)
            for field in numeric_fields:
                row.setdefault(field, None)
            issues.append("run {}: {}".format(idx, row["error"]))
        normalized.append(row)
    for idx in sorted(set(range(expected)) - seen):
        row = {"index": idx, "ok": False, "error": "missing worker result", "seeds": []}
        row.update({field: None for field in numeric_fields})
        normalized.append(row)
        issues.append("run {}: missing worker result".format(idx))
    if len(runs) != expected:
        issues.append("returned {} results instead of {}".format(len(runs), expected))
    if require_history and not issues:
        lengths = {len(row["history"]["best_fitness"]) for row in normalized}
        if len(lengths) != 1:
            issues.append("inconsistent convergence history lengths")
    if issues:
        raise ExperimentRunError(algorithm, normalized, expected, issues)
    return sorted(normalized, key=lambda row: row["index"])


def make_run_directory(dataset, experiment):
    """Create an isolated output directory without overwriting older experiments."""
    root = Path(os.environ.get("HG_IM_OUTPUT_ROOT", str(Path.cwd() / "exp_results")))
    safe = lambda text: re.sub(r'[<>:"/\\|?*]+', '_', str(text)).strip('. ') or 'dataset'
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    path = root / safe(experiment) / safe(dataset) / stamp
    path.mkdir(parents=True, exist_ok=False)
    return str(path.resolve())


def node_mapping_payload(hypergraph):
    """Use records so that numeric 1 and text '1' remain distinct in JSON."""
    return {
        "format_version": 2,
        "records": [
            {"original_id": hypergraph.get_original_id(internal),
             "original_id_type": type(hypergraph.get_original_id(internal)).__name__,
             "internal_id": internal}
            for internal in sorted(hypergraph.nodes)
        ],
    }
