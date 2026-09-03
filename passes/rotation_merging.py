"""P3: Rotation Gate Merging.

Wraps Qiskit's built-in Optimize1qGatesDecomposition pass rather than
reimplementing single-qubit rotation merging by hand (per
docs/architecture.md). It re-synthesizes each run of consecutive
single-qubit gates on the same qubit into a minimal equivalent
decomposition, which merges consecutive rotations (e.g. two RZ gates in a
row collapse into one equivalent single-qubit gate).
"""

from qiskit.circuit import QuantumCircuit
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import Optimize1qGatesDecomposition


def merge_rotation_gates(circuit: QuantumCircuit) -> QuantumCircuit:
    """Merge consecutive same-qubit single-qubit gates in `circuit`.

    Args:
        circuit: qiskit.circuit.QuantumCircuit to optimize.

    Returns:
        A new QuantumCircuit with consecutive single-qubit rotations
        merged into a minimal equivalent decomposition.
    """
    pass_manager = PassManager([Optimize1qGatesDecomposition()])
    return pass_manager.run(circuit)
