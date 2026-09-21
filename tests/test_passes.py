"""Manual verification that P1-P3 run standalone against input/example.qasm.

Not a full correctness/equivalence test suite (that's Phase 3 roadmap work
per docs/roadmap.md) — this just confirms each registered pass executes
without error on a real parsed circuit and returns a QuantumCircuit, and
that pass_registry matches the calling convention optimizer/pass_manager.py
expects.

Run directly: `python tests/test_passes.py`
Also discoverable by pytest, if installed: `pytest tests/`
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qiskit.circuit import QuantumCircuit

from parser import load_qasm
from passes import pass_registry
from passes.redundant_gate_removal import remove_redundant_gates
from passes.inverse_cancellation import cancel_inverse_gates
from passes.rotation_merging import merge_rotation_gates
from passes.gate_pattern_simplification import simplify_gate_patterns
from passes.depth_reduction import reduce_circuit_depth
from passes.operation_removal import remove_unnecessary_operations
from optimizer.equivalence import circuits_equivalent
from optimizer.pass_manager import PassManager

EXAMPLE_QASM = Path(__file__).resolve().parent.parent / "input" / "example.qasm"


def test_parser_loads_example_circuit():
    circuit = load_qasm(EXAMPLE_QASM)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == 2


def test_each_pass_runs_standalone():
    for pass_id, pass_fn in pass_registry.items():
        circuit = load_qasm(EXAMPLE_QASM)
        result = pass_fn(circuit)
        assert isinstance(result, QuantumCircuit), (
            f"{pass_id} did not return a QuantumCircuit"
        )


def test_pass_manager_runs_full_sequence():
    circuit = load_qasm(EXAMPLE_QASM)
    manager = PassManager(pass_registry)
    result = manager.run(circuit, ["P1", "P2", "P3", "P4", "P5", "P6"])
    assert isinstance(result, QuantumCircuit)


def test_p1_removes_identity_equivalent_gate():
    # RZ(2*pi) is the identity up to global phase -- RemoveIdentityEquivalent
    # should drop it and leave the unrelated H alone.
    circuit = QuantumCircuit(1)
    circuit.rz(2 * math.pi, 0)
    circuit.h(0)

    result = remove_redundant_gates(circuit)

    assert dict(result.count_ops()) == {"h": 1}
    assert circuits_equivalent(circuit, result)


def test_p1_removes_diagonal_gate_before_measurement():
    # Z is diagonal and sits immediately before a measurement, so it can't
    # affect the measured probabilities -- RemoveDiagonalGatesBeforeMeasure
    # should drop it.
    circuit = QuantumCircuit(1, 1)
    circuit.h(0)
    circuit.z(0)
    circuit.measure(0, 0)

    result = remove_redundant_gates(circuit)

    assert dict(result.count_ops()) == {"h": 1, "measure": 1}


def test_p1_does_nothing_when_no_redundant_gates():
    # Neither H nor CX is individually identity-equivalent, and there's no
    # measurement, so P1's two sub-passes have nothing to remove here.
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)

    result = remove_redundant_gates(circuit)

    assert dict(result.count_ops()) == {"h": 1, "cx": 1}
    assert circuits_equivalent(circuit, result)


def test_p2_cancels_adjacent_inverse_pair():
    circuit = QuantumCircuit(1)
    circuit.h(0)
    circuit.h(0)
    circuit.x(0)

    result = cancel_inverse_gates(circuit)

    assert dict(result.count_ops()) == {"x": 1}
    assert circuits_equivalent(circuit, result)


def test_p2_does_nothing_when_no_inverse_pairs():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)

    result = cancel_inverse_gates(circuit)

    assert dict(result.count_ops()) == {"h": 1, "cx": 1}
    assert circuits_equivalent(circuit, result)


def test_p3_merges_consecutive_rotations():
    # Two consecutive RZ gates on the same qubit re-synthesize into a
    # single equivalent single-qubit gate.
    circuit = QuantumCircuit(1)
    circuit.rz(0.3, 0)
    circuit.rz(0.4, 0)

    result = merge_rotation_gates(circuit)

    assert sum(dict(result.count_ops()).values()) == 1
    assert circuits_equivalent(circuit, result)


def test_p3_does_nothing_when_no_consecutive_rotations():
    # A lone H and a CX are each already a single gate on their qubit(s)
    # -- there's no run of consecutive single-qubit gates to merge.
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)

    result = merge_rotation_gates(circuit)

    assert dict(result.count_ops()) == {"h": 1, "cx": 1}
    assert circuits_equivalent(circuit, result)


def test_p4_does_nothing_below_minimum_template_size():
    # Every NCT template registered in gate_pattern_simplification.py
    # needs 3+ qubits, so a 2-qubit circuit can never match one.
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)

    result = simplify_gate_patterns(circuit)

    assert dict(result.count_ops()) == {"h": 1, "cx": 1}
    assert circuits_equivalent(circuit, result)


def test_p5_does_nothing_without_two_qubit_blocks():
    # H(0) and X(1) are isolated single-qubit gates on different qubits --
    # Collect2qBlocks has no same-qubit-pair run to consolidate.
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.x(1)

    result = reduce_circuit_depth(circuit)

    assert dict(result.count_ops()) == {"h": 1, "x": 1}
    assert circuits_equivalent(circuit, result)


def test_p6_does_nothing_without_barriers_or_resets():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)

    result = remove_unnecessary_operations(circuit)

    assert dict(result.count_ops()) == {"h": 1, "cx": 1}
    assert circuits_equivalent(circuit, result)


def test_p4_simplifies_a_known_nct_identity_pattern():
    # template_nct_4a_3's own gate sequence (4 CX gates over 3 qubits) is a
    # proven identity -- embedding it verbatim must collapse to nothing,
    # demonstrating P4 catches genuine multi-gate, non-adjacent patterns
    # that P1/P2/P3 cannot (see docs/reference/passes/gate_pattern_simplification.txt).
    from qiskit.circuit.library.templates.nct import template_nct_4a_3

    template = template_nct_4a_3()
    circuit = QuantumCircuit(3)
    circuit.h(0)
    for instruction in template.data:
        circuit.append(instruction.operation, instruction.qubits, instruction.clbits)
    circuit.h(2)

    result = simplify_gate_patterns(circuit)

    assert dict(result.count_ops()) == {"h": 2}
    assert circuits_equivalent(circuit, result)


def test_p5_reduces_depth_via_block_consolidation():
    # CX(0,1); RZ(0.4, 0); CX(0,1) has no exact inverse pair a cancellation
    # pass could exploit, but the whole block's net unitary is separable
    # (the two CXs disentangle each other around the RZ), so consolidating
    # the block and re-synthesizing it collapses to a single local gate.
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    circuit.rz(0.4, 0)
    circuit.cx(0, 1)

    result = reduce_circuit_depth(circuit)

    assert dict(result.count_ops()) == {"u3": 1}
    assert result.depth() < circuit.depth()
    assert circuits_equivalent(circuit, result)


def test_p5_reduces_depth_on_a_cx_run_with_no_cancelling_pairs():
    # Four CX gates on the same pair interleaved with non-cancelling
    # 1-qubit rotations: no adjacent or commutation-exposed inverse pair
    # exists here, so a pure cancellation pass (e.g. CommutativeCancellation,
    # P5's earlier implementation) is a no-op on this circuit. Block
    # consolidation + resynthesis still shrinks it, because it works from
    # the block's net unitary rather than requiring exact cancellation.
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    circuit.rz(0.3, 1)
    circuit.cx(0, 1)
    circuit.rx(0.2, 0)
    circuit.cx(0, 1)
    circuit.ry(0.1, 1)
    circuit.cx(0, 1)

    result = reduce_circuit_depth(circuit)

    assert result.count_ops()["cx"] < circuit.count_ops()["cx"]
    assert result.depth() < circuit.depth()
    assert circuits_equivalent(circuit, result)


def test_p6_removes_barriers_and_redundant_leading_reset():
    circuit = QuantumCircuit(2)
    circuit.reset(0)
    circuit.h(0)
    circuit.barrier()
    circuit.cx(0, 1)

    result = remove_unnecessary_operations(circuit)

    assert dict(result.count_ops()) == {"h": 1, "cx": 1}


def _run_manually():
    print(f"Loading {EXAMPLE_QASM}")
    original = load_qasm(EXAMPLE_QASM)
    print(f"  original: {dict(original.count_ops())}, depth={original.depth()}")

    for pass_id, pass_fn in pass_registry.items():
        circuit = load_qasm(EXAMPLE_QASM)
        result = pass_fn(circuit)
        print(
            f"  {pass_id}: {dict(result.count_ops())}, depth={result.depth()}  [ok]"
        )

    manager = PassManager(pass_registry)
    full = manager.run(load_qasm(EXAMPLE_QASM), list(pass_registry.keys()))
    print(
        f"  P1->P2->P3->P4->P5->P6 via PassManager: {dict(full.count_ops())}, "
        f"depth={full.depth()}  [ok]"
    )
    print("All passes ran standalone without errors.")


if __name__ == "__main__":
    _run_manually()
