"""Phase 3 (docs/roadmap.md): verify the pipeline holds up on 8-12 qubit
circuits, not just the 2-qubit input/example.qasm used everywhere else.

Confirms all six passes run without error and the full pipeline stays
equivalent to the original at this scale, on two circuits chosen to stress
different things:
  - input/qft_10q.qasm: a 10-qubit Quantum Fourier Transform (250 gates,
    depth 72) -- a realistic, densely-entangled structured circuit with no
    deliberately-planted redundancy.
  - input/redundant_12q.qasm: a 12-qubit circuit built with deliberate,
    dense redundancy spread across many qubits (adjacent inverse pairs,
    identity-equivalent rotations, consecutive-rotation runs, an embedded
    NCT template identity, entangling CX runs) -- the 2-qubit example.qasm
    equivalent, just bigger, so P1-P6 each have real work to do at scale.

**This file is intentionally slow** (roughly 60-100+ seconds total,
hardware-dependent) -- see "Phase 3 Scaling Notes" in docs/architecture.md
for why: P4 (TemplateOptimization) and Operator-based equivalence checking
(optimizer/equivalence.py) both scale far worse than P1/P2/P3/P5/P6 as
qubit/gate count grows. That cost is the actual finding this file exists
to produce, not a bug in the file. Run it on its own
(`pytest tests/test_scaling.py`) when you want that signal; the rest of
the suite (`pytest tests/ --ignore=tests/test_scaling.py`) stays fast for
routine iteration.

Run directly: `python tests/test_scaling.py`
Also discoverable by pytest, if installed: `pytest tests/`
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qiskit.circuit import QuantumCircuit

from optimizer.equivalence import circuits_equivalent
from optimizer.pass_manager import PassManager
from parser import load_qasm
from passes import pass_registry

INPUT_DIR = Path(__file__).resolve().parent.parent / "input"
LARGE_CIRCUITS = [INPUT_DIR / "qft_10q.qasm", INPUT_DIR / "redundant_12q.qasm"]
ALL_PASSES = list(pass_registry.keys())


def test_each_pass_runs_without_error_on_larger_circuits():
    for path in LARGE_CIRCUITS:
        for pass_id, pass_fn in pass_registry.items():
            circuit = load_qasm(path)
            result = pass_fn(circuit)
            assert isinstance(result, QuantumCircuit), (
                f"{pass_id} did not return a QuantumCircuit for {path.name}"
            )


def test_full_pipeline_stays_equivalent_on_larger_circuits():
    for path in LARGE_CIRCUITS:
        original = load_qasm(path)
        manager = PassManager(pass_registry)

        result = manager.run(load_qasm(path), ALL_PASSES)

        assert manager.executed == ALL_PASSES
        assert manager.failed == []
        assert original.num_qubits == result.num_qubits
        assert circuits_equivalent(original, result), (
            f"pipeline output not equivalent to original for {path.name}"
        )


def _run_manually():
    for path in LARGE_CIRCUITS:
        original = load_qasm(path)
        print(
            f"{path.name}: {original.num_qubits} qubits, "
            f"{len(original.data)} gates, depth={original.depth()}"
        )

        for pass_id, pass_fn in pass_registry.items():
            circuit = load_qasm(path)
            t0 = time.perf_counter()
            result = pass_fn(circuit)
            dt = time.perf_counter() - t0
            print(f"  {pass_id}: {dt:6.3f}s  ops={dict(result.count_ops())}")

        manager = PassManager(pass_registry)
        t0 = time.perf_counter()
        full = manager.run(load_qasm(path), ALL_PASSES)
        dt_pipeline = time.perf_counter() - t0

        t0 = time.perf_counter()
        equivalent = circuits_equivalent(original, full)
        dt_equiv = time.perf_counter() - t0

        print(
            f"  FULL PIPELINE: {dt_pipeline:.2f}s, ops={dict(full.count_ops())}, "
            f"depth={full.depth()} (was {original.depth()})"
        )
        print(f"  equivalence check: {dt_equiv:.2f}s, equivalent={equivalent}")

    print("All scaling tests passed.")


if __name__ == "__main__":
    _run_manually()
