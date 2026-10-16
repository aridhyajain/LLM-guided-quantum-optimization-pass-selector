"""Pure dict -> table-data helpers for the web app's results view.

Everything here takes the dict main.run_pipeline() returns (identical to
a saved results/*_comparison.json) or a saved results/determinism_*.json
dict, and reshapes it into plain rows (lists of dicts) for display.

No Streamlit import, no file or network access, and no pipeline, scoring,
or metric logic: every value is read straight out of the input dict and
only relabelled. That keeps these functions testable without Streamlit
(see webapp/tests/test_view_model.py).
"""

import json

# Keys of evaluation.metrics.circuit_metrics()'s dict, in display order.
METRIC_KEYS = ("gate_count", "depth", "cnot_count")

FALLBACK_SOURCE = "baseline_fallback"
NOT_SCORED = "not scored"


def classify_result(data):
    """Return "comparison", "determinism", or "unknown" for a loaded JSON value."""
    if not isinstance(data, dict):
        return "unknown"
    if data.get("experiment") == "determinism":
        return "determinism"
    if "llm_source" in data and "original_metrics" in data:
        return "comparison"
    return "unknown"


def is_fallback(result):
    """True when the run's LLM arm is really the fixed baseline order."""
    return result.get("llm_source") == FALLBACK_SOURCE


def format_score(score):
    """Format an explanation-consistency score; None is never shown as 0."""
    if score is None:
        return NOT_SCORED
    return f"{score:.2f}"


def format_sequence(sequence):
    """Join pass IDs into one display string, e.g. "P2 -> P3"."""
    if not sequence:
        return "(empty)"
    return " -> ".join(str(pass_id) for pass_id in sequence)


def format_elapsed(seconds):
    """Format a run duration, e.g. "42 s" or "1 min 05 s"."""
    total = int(seconds)
    if total < 60:
        return f"{total} s"
    return f"{total // 60} min {total % 60:02d} s"


def equivalence_label(flag):
    """Label an *_equivalent_to_original flag (True, False, or None).

    None means main._safe_equivalence() could not run the check (e.g. a
    non-unitary circuit), which is not the same as "not equivalent".
    """
    if flag is True:
        return "equivalent"
    if flag is False:
        return "NOT equivalent"
    return "not checked"


def metrics_rows(result):
    """Original vs LLM vs fixed-baseline metrics, one row per arm."""
    llm_label = "LLM sequence"
    if is_fallback(result):
        llm_label = "LLM sequence (baseline fallback)"

    arms = [
        ("original", "original_metrics", None),
        (llm_label, "llm_metrics", "llm_equivalent_to_original"),
        ("fixed baseline", "baseline_metrics", "baseline_equivalent_to_original"),
    ]

    rows = []
    for label, metrics_key, equivalent_key in arms:
        metrics = result.get(metrics_key) or {}
        row = {"arm": label}
        for metric in METRIC_KEYS:
            row[metric] = metrics.get(metric)
        if equivalent_key is None:
            row["equivalent_to_original"] = "(reference)"
        else:
            row["equivalent_to_original"] = equivalence_label(
                result.get(equivalent_key)
            )
        rows.append(row)
    return rows


def sequence_rows(sequence, reasoning=None):
    """One row per pass in a sequence, with its reasoning text if any."""
    reasoning = reasoning or {}
    return [
        {"step": step, "pass": pass_id, "reasoning": reasoning.get(pass_id, "")}
        for step, pass_id in enumerate(sequence or [], start=1)
    ]


def skipped_rows(skipped):
    """Rows for a *_skipped_passes list.

    PassManager.failed holds (pass_id, message) pairs, which arrive as
    tuples from a live run and as two-item lists from saved JSON.
    """
    rows = []
    for entry in skipped or []:
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            rows.append({"pass": entry[0], "error": str(entry[1])})
        else:
            rows.append({"pass": str(entry), "error": ""})
    return rows


def _metric_movement(metric, pass_result):
    """Describe one metric's metric_results entry for one pass.

    metric_results[metric] is True only when the metric decreased, so
    False covers both "unchanged" and "increased" -- hence "no decrease".
    """
    metric_results = pass_result.get("metric_results") or {}
    if metric not in metric_results:
        return "not tracked"

    label = "decreased" if metric_results[metric] else "no decrease"

    before = (pass_result.get("before_metrics") or {}).get(metric)
    after = (pass_result.get("after_metrics") or {}).get(metric)
    if before is None or after is None:
        return label
    return f"{label} ({before} -> {after})"


def consistency_rows(explanation_consistency):
    """Per-pass explanation-consistency rows for one arm.

    A per-pass result may lack "state" (verify_explanations()'s "No
    execution state found" case) or the metric fields (UNKNOWN_PASS);
    those carry a "reason" instead, shown in an extra column that is only
    added when at least one pass has one.
    """
    results = (explanation_consistency or {}).get("results") or {}

    rows = []
    for pass_id, pass_result in results.items():
        row = {
            "pass": pass_id,
            "state": pass_result.get("state") or "(none)",
            "specific_via": pass_result.get("specific_via") or "none",
            "claimed_metrics": ", ".join(pass_result.get("claimed_metrics") or [])
            or "none",
        }
        for metric in METRIC_KEYS:
            row[metric] = _metric_movement(metric, pass_result)
        row["reason"] = pass_result.get("reason", "")
        rows.append(row)

    if not any(row["reason"] for row in rows):
        for row in rows:
            del row["reason"]
    return rows


def llm_score_summary(result):
    """The LLM arm's score, or "not scored" on a baseline_fallback run."""
    consistency = result.get("llm_explanation_consistency") or {}
    score = consistency.get("score")

    if is_fallback(result) or score is None:
        return {
            "scored": False,
            "label": NOT_SCORED,
            "reason": consistency.get("reason", ""),
        }
    return {"scored": True, "label": format_score(score), "reason": ""}


def baseline_score_summary(result):
    """The fixed-baseline arm's score plus its canned-reasoning-control note."""
    consistency = result.get("baseline_explanation_consistency") or {}
    return {
        "label": format_score(consistency.get("score")),
        "note": consistency.get("note", ""),
    }


def determinism_meta_rows(data):
    """Field/value rows for a determinism file's experiment settings."""
    return [
        {"field": field, "value": str(data.get(field, ""))}
        for field in ("circuit_id", "model", "temperature", "timestamp")
    ]


def determinism_metric_rows(data):
    """Field/value rows for a determinism file's "metrics" block."""
    metrics = data.get("metrics") or {}
    return [
        {"metric": "number_of_runs", "value": str(metrics.get("number_of_runs", ""))},
        {
            "metric": "number_of_unique_sequences",
            "value": str(metrics.get("number_of_unique_sequences", "")),
        },
        {
            "metric": "most_common_sequence",
            "value": format_sequence(metrics.get("most_common_sequence")),
        },
        {
            "metric": "exact_match_rate",
            "value": str(metrics.get("exact_match_rate", "")),
        },
    ]


def determinism_sequence_count_rows(data):
    """Rows for "unique_sequence_counts", whose keys are JSON-encoded lists."""
    counts = (data.get("metrics") or {}).get("unique_sequence_counts") or {}

    rows = []
    for encoded, count in counts.items():
        try:
            sequence = format_sequence(json.loads(encoded))
        except (TypeError, ValueError):
            sequence = str(encoded)
        rows.append({"sequence": sequence, "runs": count})
    return rows


def determinism_run_rows(data):
    """One row per run, flagging any whose source is baseline_fallback."""
    rows = []
    for run in data.get("runs") or []:
        source = run.get("source")
        rows.append(
            {
                "run": run.get("run_index"),
                "sequence": format_sequence(run.get("sequence")),
                "source": str(source),
                "attempts": run.get("attempts"),
                "flag": "FALLBACK - not an LLM result"
                if source == FALLBACK_SOURCE
                else "",
            }
        )
    return rows


def fallback_run_indexes(data):
    """run_index of every run whose source is baseline_fallback."""
    return [
        run.get("run_index")
        for run in data.get("runs") or []
        if run.get("source") == FALLBACK_SOURCE
    ]
