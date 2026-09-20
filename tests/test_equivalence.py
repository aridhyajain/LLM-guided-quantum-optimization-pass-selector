"""Tests for optimizer/equivalence.py.

Covers: identical circuits compare equal, a genuinely different circuit
compares unequal, global-phase-only differences are still reported
equivalent (the whole reason Operator.equiv() is used instead of exact
matrix equality), per-pass and full-pipeline equivalence checking, and
that a non-unitary circuit (containing a measurement) raises a clear
EquivalenceCheckError instead of an opaque Qiskit error.

Run directly: `python tests/test_equivalence.py`
Also discoverable by pytest, if installed: `pytest tests/`
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import math

from qiskit.circuit import QuantumCircuit

from optimizer.equivalence import (
    EquivalenceCheckError,
    check_pass_equivalence,
    check_pipeline_equivalence,
    circuits_equivalent,
)
from optimizer.pass_manager import PassManager
from parser import load_qasm
from passes import pass_registry
from passes.inverse_cancellation import cancel_inverse_gates

EXAMPLE_QASM = Path(__file__).resolve().parent.parent / "input" / "example.qasm"


def _silently_corrupting_pass(circuit):
    # Stands in for a hypothetical buggy pass: it looks like a normal
    # (circuit) -> circuit transform, but it appends an extra gate that
    # changes the circuit's unitary -- exactly the failure mode equivalence
    # checking exists to catch.
    corrupted = circuit.copy()
    corrupted.x(0)
    return corrupted


def test_identical_circuits_are_equivalent():
    circuit = load_qasm(EXAMPLE_QASM)
    assert circuits_equivalent(circuit, circuit.copy())


def test_functionally_different_circuits_are_not_equivalent():
    original = QuantumCircuit(1)
    original.h(0)

    different = QuantumCircuit(1)
    different.x(0)

    assert not circuits_equivalent(original, different)


def test_global_phase_only_difference_is_still_equivalent():
    # Same operation, differing only by an explicit global phase -- exact
    # matrix equality would treat these as different, Operator.equiv()
    # (which this project uses) correctly treats them as equivalent.
    original = QuantumCircuit(1)
    original.x(0)

    phased = QuantumCircuit(1)
    phased.x(0)
    phased.global_phase += math.pi / 3

    assert circuits_equivalent(original, phased)


def test_mismatched_qubit_counts_are_not_equivalent():
    small = QuantumCircuit(1)
    small.x(0)

    large = QuantumCircuit(2)
    large.x(0)

    assert not circuits_equivalent(small, large)


def test_check_pass_equivalence_returns_result_and_verdict():
    circuit = load_qasm(EXAMPLE_QASM)
    is_equivalent, result = check_pass_equivalence(cancel_inverse_gates, circuit)

    assert is_equivalent
    assert dict(result.count_ops()) != dict(circuit.count_ops())  # P2 does remove h;h/x;x here


def test_full_pipeline_stays_equivalent_across_all_six_passes():
    from optimizer.pass_manager import PassManager

    original = load_qasm(EXAMPLE_QASM)
    manager = PassManager(pass_registry)
    optimized = manager.run(load_qasm(EXAMPLE_QASM), list(pass_registry.keys()))

    assert check_pipeline_equivalence(original, optimized)


def test_check_pass_equivalence_catches_a_deliberately_broken_pass():
    # Proves the safety net actually works, not just that it passes on
    # already-correct passes: a pass that silently corrupts a circuit's
    # behavior must be reported as NOT equivalent, not waved through.
    circuit = QuantumCircuit(1)
    circuit.h(0)

    is_equivalent, result = check_pass_equivalence(_silently_corrupting_pass, circuit)

    assert not is_equivalent
    assert dict(result.count_ops()) == {"h": 1, "x": 1}


def test_pipeline_equivalence_catches_a_broken_pass_mixed_with_real_ones():
    # Same guarantee, exercised through the full PassManager execution path
    # (not just the low-level circuits_equivalent/check_pass_equivalence
    # helpers) -- a broken pass sitting between two real passes must still
    # cause check_pipeline_equivalence to report False.
    registry = dict(pass_registry)
    registry["BROKEN"] = _silently_corrupting_pass

    original = QuantumCircuit(1)
    original.h(0)

    manager = PassManager(registry)
    result = manager.run(original.copy(), ["P1", "BROKEN", "P6"])

    assert manager.executed == ["P1", "BROKEN", "P6"]
    assert not check_pipeline_equivalence(original, result)


def test_non_unitary_circuit_raises_clear_error():
    original = QuantumCircuit(1, 1)
    original.h(0)

    measured = QuantumCircuit(1, 1)
    measured.h(0)
    measured.measure(0, 0)

    try:
        circuits_equivalent(original, measured)
    except EquivalenceCheckError:
        pass
    else:
        raise AssertionError(
            "circuits_equivalent should have raised EquivalenceCheckError "
            "for a circuit containing a measurement"
        )


def _run_manually():
    test_identical_circuits_are_equivalent()
    test_functionally_different_circuits_are_not_equivalent()
    test_global_phase_only_difference_is_still_equivalent()
    test_mismatched_qubit_counts_are_not_equivalent()
    test_check_pass_equivalence_returns_result_and_verdict()
    test_full_pipeline_stays_equivalent_across_all_six_passes()
    test_check_pass_equivalence_catches_a_deliberately_broken_pass()
    test_pipeline_equivalence_catches_a_broken_pass_mixed_with_real_ones()
    test_non_unitary_circuit_raises_clear_error()
    print("All equivalence tests passed.")


if __name__ == "__main__":
    _run_manually()
