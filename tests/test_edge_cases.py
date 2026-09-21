"""Edge-case circuit shapes: empty circuits, single-gate circuits, and
circuits containing only non-unitary operations (measurement/reset).

Phase 1/2's tests exercised passes on a normal 2-qubit circuit with real
gates; this file covers the boundary shapes docs/roadmap.md's Phase 3 M1
calls out explicitly, so a pass that only works "when there's something
reasonable in the circuit" gets caught here rather than in production use.

Run directly: `python tests/test_edge_cases.py`
Also discoverable by pytest, if installed: `pytest tests/`
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qiskit.circuit import QuantumCircuit

from optimizer.equivalence import (
    EquivalenceCheckError,
    circuits_equivalent,
)
from optimizer.pass_manager import PassManager
from passes import pass_registry

ALL_PASSES = list(pass_registry.keys())


def test_all_passes_run_on_an_empty_circuit():
    circuit = QuantumCircuit(3)  # no operations at all

    manager = PassManager(pass_registry)
    result = manager.run(circuit.copy(), ALL_PASSES)

    assert manager.executed == ALL_PASSES
    assert manager.failed == []
    assert dict(result.count_ops()) == {}
    assert circuits_equivalent(circuit, result)


def test_each_pass_individually_handles_an_empty_circuit():
    for pass_id, pass_fn in pass_registry.items():
        circuit = QuantumCircuit(2)
        result = pass_fn(circuit)
        assert isinstance(result, QuantumCircuit), (
            f"{pass_id} did not return a QuantumCircuit for an empty circuit"
        )
        assert dict(result.count_ops()) == {}


def test_all_passes_run_on_a_single_gate_circuit():
    circuit = QuantumCircuit(1)
    circuit.h(0)

    manager = PassManager(pass_registry)
    result = manager.run(circuit.copy(), ALL_PASSES)

    assert manager.executed == ALL_PASSES
    assert manager.failed == []
    assert circuits_equivalent(circuit, result)


def test_each_pass_individually_handles_a_single_gate_circuit():
    for pass_id, pass_fn in pass_registry.items():
        circuit = QuantumCircuit(1)
        circuit.h(0)
        result = pass_fn(circuit)
        assert isinstance(result, QuantumCircuit), (
            f"{pass_id} did not return a QuantumCircuit for a single-gate circuit"
        )


def test_all_passes_run_on_a_measurement_only_circuit():
    # No gates at all, just a measurement -- non-unitary, so equivalence
    # checking is expected to raise (covered separately below), but every
    # pass must still run without crashing.
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    manager = PassManager(pass_registry)
    result = manager.run(circuit.copy(), ALL_PASSES)

    assert manager.executed == ALL_PASSES
    assert manager.failed == []
    assert dict(result.count_ops()) == {"measure": 1}


def test_measurement_only_circuit_equivalence_check_raises_clear_error():
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    manager = PassManager(pass_registry)
    result = manager.run(circuit.copy(), ALL_PASSES)

    try:
        circuits_equivalent(circuit, result)
    except EquivalenceCheckError:
        pass
    else:
        raise AssertionError(
            "circuits_equivalent should have raised EquivalenceCheckError "
            "for a measurement-only circuit"
        )


def test_all_passes_run_on_a_reset_only_circuit():
    # A leading reset on a qubit already in |0> is provably redundant
    # (P6's RemoveResetInZeroState) -- this circuit collapses to nothing,
    # but every pass must handle it without error along the way.
    circuit = QuantumCircuit(1)
    circuit.reset(0)

    manager = PassManager(pass_registry)
    result = manager.run(circuit.copy(), ALL_PASSES)

    assert manager.executed == ALL_PASSES
    assert manager.failed == []
    assert dict(result.count_ops()) == {}


def _run_manually():
    test_all_passes_run_on_an_empty_circuit()
    test_each_pass_individually_handles_an_empty_circuit()
    test_all_passes_run_on_a_single_gate_circuit()
    test_each_pass_individually_handles_a_single_gate_circuit()
    test_all_passes_run_on_a_measurement_only_circuit()
    test_measurement_only_circuit_equivalence_check_raises_clear_error()
    test_all_passes_run_on_a_reset_only_circuit()
    print("All edge-case tests passed.")


if __name__ == "__main__":
    _run_manually()
