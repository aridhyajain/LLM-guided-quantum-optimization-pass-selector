"""Manual verification that P1-P3 run standalone against input/example.qasm.

Not a full correctness/equivalence test suite (that's Phase 3 roadmap work
per docs/roadmap.md) — this just confirms each registered pass executes
without error on a real parsed circuit and returns a QuantumCircuit, and
that pass_registry matches the calling convention optimizer/pass_manager.py
expects.

Run directly: `python tests/test_passes.py`
Also discoverable by pytest, if installed: `pytest tests/`
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qiskit.circuit import QuantumCircuit

from parser import load_qasm
from passes import pass_registry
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
    result = manager.run(circuit, ["P1", "P2", "P3"])
    assert isinstance(result, QuantumCircuit)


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
    full = manager.run(load_qasm(EXAMPLE_QASM), ["P1", "P2", "P3"])
    print(
        f"  P1->P2->P3 via PassManager: {dict(full.count_ops())}, "
        f"depth={full.depth()}  [ok]"
    )
    print("All passes ran standalone without errors.")


if __name__ == "__main__":
    _run_manually()
