"""Quantum IR definition.

Per docs/architecture.md, this project does not define a custom IR class.
A `qiskit.QuantumCircuit` object (produced by parser/load_qasm) serves
directly as our Quantum IR. This module just re-exports that type under a
project-local name for import clarity, plus a small validation helper, so
other modules can depend on `ir.QuantumIR` / `ir.is_valid_ir` without
caring that it's a straight Qiskit passthrough.
"""

from qiskit.circuit import QuantumCircuit

QuantumIR = QuantumCircuit


def is_valid_ir(obj) -> bool:
    """Check whether `obj` is a valid Quantum IR object.

    Args:
        obj: any object to check.

    Returns:
        True if `obj` is a qiskit.circuit.QuantumCircuit instance, else False.
    """
    return isinstance(obj, QuantumCircuit)
