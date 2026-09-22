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
reasoning contains a *specific* relevant concept (not just an echo of
the pass's own canonical name, see PASS_NAMES / `keyword_match_specific`
below) and the corresponding measurable effect is observed between that
pass's before/after circuit states.
"""

import re

from .metrics import circuit_metrics


# Canonical display name for each pass, per docs/architecture.md's "The Six
# Passes" table. Used to stop a keyword match from being credited when the
# explanation is really just echoing the pass's own name (e.g. "Redundant
# Gate Removal" for P1) rather than describing a genuine mechanism.
PASS_NAMES = {
    "P1": "Redundant Gate Removal",
    "P2": "Inverse Gate Cancellation",
    "P3": "Rotation Gate Merging",
    "P4": "Gate Pattern Simplification",
    "P5": "Circuit Depth Reduction",
    "P6": "Unnecessary Operation Removal",
}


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
    """Check whether an explanation mentions a concept relevant to a pass.

    This is the raw, generic-or-specific substring match: it does not
    distinguish a keyword that only reflects the pass's own canonical
    name (see `_has_specific_keyword`) from a keyword that reflects a
    genuine claim about mechanism.
    """
    text = _normalise_text(explanation)

    return any(keyword in text for keyword in keywords)


def _matched_keywords(explanation, keywords):
    """Return every rule keyword that appears in the explanation text."""
    text = _normalise_text(explanation)

    return [keyword for keyword in keywords if keyword in text]


def _tokenize_words(text):
    """Split text into lowercase alphanumeric words."""
    return re.findall(r"[a-z0-9]+", text.lower())


PASS_NAME_TOKENS = {
    pass_id: _tokenize_words(name) for pass_id, name in PASS_NAMES.items()
}


# Suffixes stripped when stemming a word for name-echo comparison, longest
# first so e.g. "cancellation" matches "-ation" rather than the shorter
# "-s"/"-al" candidates that could also technically fit.
_STEM_SUFFIXES = ("ation", "ing", "ed", "al", "s")


def _stem_word(word):
    """Strip a common suffix so word-form variants line up for comparison.

    Plain substring containment misses variants where the root changes
    right at the suffix boundary -- "remove" vs "Removal", "merge" vs
    "Merging" -- since the final root letter differs (remov-e/remov-al,
    merg-e/merg-ing) even though both are the same underlying word.
    """
    for suffix in _STEM_SUFFIXES:
        if len(word) > len(suffix) and word.endswith(suffix):
            return word[: -len(suffix)]

    return word


def _is_pass_name_echo(keyword, pass_id):
    """Check whether `keyword` only reflects words from the pass's own name.

    Word-level, stemmed comparison: a keyword word counts as an echo if
    its stem equals, or is a superstring/substring of, the stem of a word
    in the pass's canonical name (e.g. "cancel" against P2's
    "Cancellation", "remove" against P1's "Removal", "merge" against P3's
    "Merging"). A keyword only counts as a genuine, specific match if at
    least one of its words is unrelated to the pass's own name (e.g.
    "identity", "pair", "layer").
    """
    name_words = PASS_NAME_TOKENS.get(pass_id, [])
    keyword_words = _tokenize_words(keyword)

    if not keyword_words or not name_words:
        return False

    name_stems = [_stem_word(word) for word in name_words]

    return all(
        any(
            kw_stem == nw_stem or kw_stem in nw_stem or nw_stem in kw_stem
            for nw_stem in name_stems
        )
        for kw_stem in (_stem_word(word) for word in keyword_words)
    )


def _has_specific_keyword(explanation, keywords, pass_id):
    """Check for a keyword match that isn't just an echo of the pass's name."""
    matched = _matched_keywords(explanation, keywords)

    return any(not _is_pass_name_echo(keyword, pass_id) for keyword in matched)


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
            Detailed verification result for the individual pass. The
            "state" field is always present and is one of:
              - "CONSISTENT": specific keyword match AND measurable effect
              - "NO_OP": specific keyword match, but no measurable effect
              - "UNEXPLAINED_EFFECT": no specific keyword match, but there
                WAS a measurable effect
              - "CONTRADICTED": no specific keyword match and no
                measurable effect
              - "UNKNOWN_PASS": pass_id isn't in PASS_RULES; no metrics
                are computed in this case
            "consistent" is a bool, exactly (state == "CONSISTENT").
    """

    if pass_id not in PASS_RULES:
        return {
            "pass_id": pass_id,
            "consistent": False,
            "state": "UNKNOWN_PASS",
            "reason": "Unknown pass ID.",
        }

    rule = PASS_RULES[pass_id]

    keyword_match_generic_or_specific = _has_relevant_keyword(
        explanation,
        rule["keywords"],
    )
    keyword_match_specific = _has_specific_keyword(
        explanation,
        rule["keywords"],
        pass_id,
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

    if keyword_match_specific and measurable_effect:
        state = "CONSISTENT"
    elif keyword_match_specific and not measurable_effect:
        state = "NO_OP"
    elif not keyword_match_specific and measurable_effect:
        state = "UNEXPLAINED_EFFECT"
    else:
        state = "CONTRADICTED"

    consistent = state == "CONSISTENT"

    return {
        "pass_id": pass_id,
        "consistent": consistent,
        "state": state,
        "keyword_match_specific": keyword_match_specific,
        "keyword_match_generic_or_specific": keyword_match_generic_or_specific,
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