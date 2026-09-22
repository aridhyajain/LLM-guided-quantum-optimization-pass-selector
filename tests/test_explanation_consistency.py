"""Tests for evaluation/explanation_consistency.py.

Covers two fixes over the original keyword-substring-only scoring:

1. Pass-name echo no longer earns keyword credit. `_has_specific_keyword`
   (backed by `PASS_NAMES`) only counts a keyword match as "specific" when
   it isn't just a restatement of the pass's own canonical name -- the old
   `_has_relevant_keyword` raw match is kept (surfaced as
   `keyword_match_generic_or_specific`) for transparency, but no longer
   drives the "consistent" determination.
2. `verify_pass_explanation()` now reports a four-value "state" field
   (CONSISTENT / NO_OP / UNEXPLAINED_EFFECT / CONTRADICTED) instead of
   collapsing "pass had nothing to do" and "explanation was wrong" into
   the same `consistent=False`. `consistent` stays a bool, exactly
   `state == "CONSISTENT"`, so main.py's existing usage is unaffected.

Run directly: `python tests/test_explanation_consistency.py`
Also discoverable by pytest, if installed: `pytest tests/`
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qiskit.circuit import QuantumCircuit

from evaluation.explanation_consistency import (
    PASS_NAMES,
    verify_pass_explanation,
)
from optimizer.pass_manager import PassManager
from passes import pass_registry
from parser import load_qasm
from llm.client import BASELINE_REASONING

EXAMPLE_QASM = Path(__file__).resolve().parent.parent / "input" / "example.qasm"


def _flat_circuit(num_qubits, num_gates):
    """A circuit with `num_gates` H gates on qubit 0 (plus other idle qubits)."""
    circuit = QuantumCircuit(num_qubits)
    for _ in range(num_gates):
        circuit.h(0)
    return circuit


# ---------------------------------------------------------------------------
# Fix 1: pass-name echo shouldn't earn specific keyword credit.
# ---------------------------------------------------------------------------

def test_canonical_name_only_reasoning_is_not_specific_for_every_pass():
    before = _flat_circuit(2, 2)
    after = _flat_circuit(2, 2)  # unchanged; only the keyword match matters here

    for pass_id, name in PASS_NAMES.items():
        result = verify_pass_explanation(pass_id, name, before, after)

        assert result["keyword_match_specific"] is False, (
            f"{pass_id}: canonical name alone should not earn specific "
            f"keyword credit, got {result}"
        )
        # The old raw/generic match is still expected to fire -- the name
        # itself is built from the pass's own keywords.
        assert result["keyword_match_generic_or_specific"] is True, (
            f"{pass_id}: canonical name should still satisfy the raw match"
        )


def test_p1_identity_gate_language_is_specific():
    before = _flat_circuit(1, 2)
    after = _flat_circuit(1, 1)

    explanation = (
        "Detected an identity-equivalent gate, so it added no effect and "
        "was removed."
    )
    result = verify_pass_explanation("P1", explanation, before, after)

    assert result["keyword_match_specific"] is True
    assert result["state"] == "CONSISTENT"
    assert result["consistent"] is True


def test_p1_bare_remove_is_not_specific():
    # "remove" is just the verb form of P1's own "Removal" -- substring
    # containment alone misses this (remov-e vs remov-al diverge right at
    # the suffix), so it must be caught via stemming instead.
    before = _flat_circuit(2, 2)
    after = _flat_circuit(2, 2)

    explanation = "This gate no longer serves a purpose so we remove it."
    result = verify_pass_explanation("P1", explanation, before, after)

    assert result["keyword_match_specific"] is False


def test_p3_bare_merge_is_not_specific():
    # "merge" is just the verb form of P3's own "Merging" -- same
    # suffix-boundary issue as "remove"/"Removal" above.
    before = _flat_circuit(2, 2)
    after = _flat_circuit(2, 2)

    explanation = "The two consecutive operations were folded together using a merge."
    result = verify_pass_explanation("P3", explanation, before, after)

    assert result["keyword_match_specific"] is False


def test_mechanism_language_is_specific_for_every_pass():
    mechanism_explanations = {
        "P1": (
            "Detected an identity-equivalent gate, so it added no effect "
            "and was removed."
        ),
        "P2": "Two adjacent gates formed an inverse pair and cancelled out.",
        "P3": "Combined several single-qubit rotations into one.",
        "P4": (
            "Matched a known gate template and used a rewrite to an "
            "equivalent form."
        ),
        "P5": "Increased parallelism, shortening the critical path across layers.",
        "P6": "Dropped a barrier that had become a no-op after simplification.",
    }

    before = _flat_circuit(2, 2)
    after = _flat_circuit(2, 2)

    for pass_id, explanation in mechanism_explanations.items():
        result = verify_pass_explanation(pass_id, explanation, before, after)

        assert result["keyword_match_specific"] is True, (
            f"{pass_id}: expected mechanism language to be a specific "
            f"match, got {result}"
        )


# ---------------------------------------------------------------------------
# Fix 2: the four-value "state" field.
# ---------------------------------------------------------------------------

SPECIFIC_P1_EXPLANATION = (
    "Detected an identity-equivalent gate, so it added no effect and was "
    "removed."
)
GENERIC_P1_EXPLANATION = PASS_NAMES["P1"]  # pure name echo, no mechanism


def test_state_consistent_specific_keyword_and_measurable_effect():
    before = _flat_circuit(1, 2)
    after = _flat_circuit(1, 1)  # gate_count decreased

    result = verify_pass_explanation("P1", SPECIFIC_P1_EXPLANATION, before, after)

    assert result["state"] == "CONSISTENT"
    assert result["consistent"] is True


def test_state_no_op_specific_keyword_but_no_measurable_effect():
    before = _flat_circuit(1, 2)
    after = _flat_circuit(1, 2)  # gate_count unchanged

    result = verify_pass_explanation("P1", SPECIFIC_P1_EXPLANATION, before, after)

    assert result["state"] == "NO_OP"
    assert result["consistent"] is False


def test_state_unexplained_effect_no_specific_keyword_but_measurable_effect():
    before = _flat_circuit(1, 2)
    after = _flat_circuit(1, 1)  # gate_count decreased

    result = verify_pass_explanation("P1", GENERIC_P1_EXPLANATION, before, after)

    assert result["state"] == "UNEXPLAINED_EFFECT"
    assert result["consistent"] is False


def test_state_contradicted_no_specific_keyword_and_no_measurable_effect():
    before = _flat_circuit(1, 2)
    after = _flat_circuit(1, 2)  # gate_count unchanged

    result = verify_pass_explanation("P1", GENERIC_P1_EXPLANATION, before, after)

    assert result["state"] == "CONTRADICTED"
    assert result["consistent"] is False


def test_state_unknown_pass():
    before = _flat_circuit(1, 1)
    after = _flat_circuit(1, 1)

    result = verify_pass_explanation("P99", "irrelevant", before, after)

    assert result["state"] == "UNKNOWN_PASS"
    assert result["consistent"] is False


# ---------------------------------------------------------------------------
# Regression: BASELINE_REASONING (llm/client.py) no longer scores as
# CONSISTENT now that name-echoing doesn't earn free credit.
# ---------------------------------------------------------------------------

def test_baseline_reasoning_no_longer_scores_consistent():
    circuit = load_qasm(EXAMPLE_QASM)
    manager = PassManager(pass_registry)
    sequence = ["P1", "P2", "P3", "P4", "P5", "P6"]

    steps = manager.run_with_states(circuit, sequence)
    states_by_pass = {step["pass_id"]: step for step in steps}

    allowed_non_consistent_states = {"NO_OP", "UNEXPLAINED_EFFECT", "CONTRADICTED"}

    for pass_id in sequence:
        step = states_by_pass[pass_id]
        explanation = BASELINE_REASONING[pass_id]

        result = verify_pass_explanation(
            pass_id, explanation, step["before"], step["after"]
        )

        assert result["keyword_match_specific"] is False, (
            f"{pass_id}: BASELINE_REASONING is a pure name echo and should "
            f"not earn specific keyword credit, got {result}"
        )
        assert result["state"] != "CONSISTENT", (
            f"{pass_id}: BASELINE_REASONING should never score CONSISTENT "
            f"now that name-echoing doesn't earn free credit, got {result}"
        )
        assert result["state"] in allowed_non_consistent_states
        assert result["consistent"] is False


def _run_manually():
    test_canonical_name_only_reasoning_is_not_specific_for_every_pass()
    test_p1_identity_gate_language_is_specific()
    test_p1_bare_remove_is_not_specific()
    test_p3_bare_merge_is_not_specific()
    test_mechanism_language_is_specific_for_every_pass()
    test_state_consistent_specific_keyword_and_measurable_effect()
    test_state_no_op_specific_keyword_but_no_measurable_effect()
    test_state_unexplained_effect_no_specific_keyword_but_measurable_effect()
    test_state_contradicted_no_specific_keyword_and_no_measurable_effect()
    test_state_unknown_pass()
    test_baseline_reasoning_no_longer_scores_consistent()
    print("All explanation-consistency tests passed.")


if __name__ == "__main__":
    _run_manually()
