"""Evaluate whether LLM explanations match the effect of each pass.

The LLM provides:
    - an ordered sequence of pass IDs
    - a reasoning statement for each selected pass

This module evaluates each pass independently using the circuit state
before and after that specific pass.

Rules are intentionally simple and measurable:
    P1 -> redundant/identity-like operations are reduced
    P2 -> inverse gate cancellation reduces gate count and/or CNOT count
    P3 -> consecutive single-qubit operations are merged/reduced
    P4 -> gate-pattern simplification reduces gate count and/or depth
    P5 -> circuit depth is reduced
    P6 -> unnecessary operations such as barriers/resets are reduced

A pass is considered explanation-consistent only when the stated
reasoning contains a relevant concept and the corresponding measurable
effect is observed between that pass's before/after circuit states.
"""

from .metrics import circuit_metrics


# Keywords connect an explanation to the measurable effect expected
# from each optimization pass.
PASS_RULES = {
    "P1": {
        "keywords": [
            "redundant",
            "identity",
            "unnecessary",
            "no effect",
            "remove",
            "removal",
        ],
        "metrics": ["gate_count"],
    },
    "P2": {
        "keywords": [
            "inverse",
            "cancel",
            "cancellation",
            "pair",
            "adjacent",
        ],
        "metrics": ["gate_count", "cnot_count"],
    },
    "P3": {
        "keywords": [
            "rotation",
            "merge",
            "merging",
            "combine",
            "single-qubit",
            "single qubit",
        ],
        "metrics": ["gate_count"],
    },
    "P4": {
        "keywords": [
            "pattern",
            "simplif",
            "template",
            "rewrite",
            "equivalent",
        ],
        "metrics": ["gate_count", "depth"],
    },
    "P5": {
        "keywords": [
            "depth",
            "parallel",
            "layer",
            "depth reduction",
        ],
        "metrics": ["depth"],
    },
    "P6": {
        "keywords": [
            "unnecessary",
            "barrier",
            "reset",
            "operation",
            "remove",
            "removal",
            "no-op",
            "no op",
        ],
        "metrics": ["gate_count"],
    },
}


def _normalise_text(text):
    """Convert explanation text into a simple lowercase string."""
    if text is None:
        return ""

    return str(text).lower().strip()


def _has_relevant_keyword(explanation, keywords):
    """Check whether an explanation mentions a concept relevant to a pass."""
    text = _normalise_text(explanation)

    return any(keyword in text for keyword in keywords)


def _metric_decreased(before, after, metric):
    """Return True when a selected metric decreased after a pass."""
    return after[metric] < before[metric]


def verify_pass_explanation(pass_id, explanation, before, after):
    """
    Verify one pass-specific explanation.

    Inputs:
        pass_id (str):
            Optimization pass ID such as P1 or P5.

        explanation (str):
            Explanation supplied by the LLM for that pass.

        before (QuantumCircuit):
            Circuit immediately before the pass.

        after (QuantumCircuit):
            Circuit immediately after the pass.

    Output:
        dict:
            Detailed verification result for the individual pass.
    """

    if pass_id not in PASS_RULES:
        return {
            "pass_id": pass_id,
            "consistent": False,
            "reason": "Unknown pass ID.",
        }

    rule = PASS_RULES[pass_id]

    keyword_match = _has_relevant_keyword(
        explanation,
        rule["keywords"],
    )

    before_metrics = circuit_metrics(before)
    after_metrics = circuit_metrics(after)

    metric_results = {}

    for metric in rule["metrics"]:
        metric_results[metric] = _metric_decreased(
            before_metrics,
            after_metrics,
            metric,
        )

    measurable_effect = any(metric_results.values())

    consistent = keyword_match and measurable_effect

    return {
        "pass_id": pass_id,
        "consistent": consistent,
        "keyword_match": keyword_match,
        "measurable_effect": measurable_effect,
        "metric_results": metric_results,
        "before_metrics": before_metrics,
        "after_metrics": after_metrics,
    }


def verify_explanations(sequence, reasoning, states):
    """
    Verify explanations for all passes in the LLM-selected sequence.

    Inputs:
        sequence (list[str]):
            Ordered pass IDs selected by the LLM.

        reasoning (dict):
            Mapping from pass ID to its explanation.

        states (list[dict]):
            Output from PassManager.run_with_states().

    Output:
        dict:
            Per-pass results and overall consistency score.
    """

    state_by_pass = {
        state["pass_id"]: state
        for state in states
    }

    results = {}

    for pass_id in sequence:
        state = state_by_pass.get(pass_id)

        if state is None:
            results[pass_id] = {
                "pass_id": pass_id,
                "consistent": False,
                "reason": "No execution state found for this pass.",
            }
            continue

        explanation = reasoning.get(pass_id, "")

        results[pass_id] = verify_pass_explanation(
            pass_id,
            explanation,
            state["before"],
            state["after"],
        )

    score = score_explanation_consistency(results)

    return {
        "results": results,
        "score": score,
    }


def score_explanation_consistency(results):
    """
    Calculate the proportion of pass explanations that are consistent.

    Inputs:
        results (dict):
            Mapping of pass ID to verification result.

    Output:
        float:
            Consistency score between 0.0 and 1.0.
    """

    if not results:
        return 0.0

    correct = sum(
        1
        for result in results.values()
        if result.get("consistent", False)
    )

    return correct / len(results)