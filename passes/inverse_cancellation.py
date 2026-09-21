"""P2: Inverse Gate Cancellation.

Wraps Qiskit's built-in InverseCancellation pass rather than reimplementing
back-to-back inverse-gate detection by hand (per docs/architecture.md).
With no explicit `gates_to_cancel`, Qiskit uses its own default list of
self-inverse gates (H, X, Y, Z, CX, CY, CZ, SWAP, ...) and inverse gate
pairs (T/Tdg, S/Sdg, SX/SXdg, ...).
"""

from qiskit.circuit import QuantumCircuit
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import InverseCancellation


def cancel_inverse_gates(circuit: QuantumCircuit) -> QuantumCircuit:
    """Cancel adjacent gate pairs in `circuit` that are inverses of each other.

    Args:
        circuit: qiskit.circuit.QuantumCircuit to optimize.

    Returns:
        A new QuantumCircuit with back-to-back inverse gate pairs removed.
    """
    pass_manager = PassManager([InverseCancellation()])
    return pass_manager.run(circuit)
