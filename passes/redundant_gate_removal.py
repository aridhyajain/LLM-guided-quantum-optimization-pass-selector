"""P1: Redundant Gate Removal.

Wraps two existing Qiskit passes rather than reimplementing gate-level
redundancy detection by hand (per docs/architecture.md):
  - RemoveIdentityEquivalent: drops gates whose effect is negligibly close
    to the identity (up to global phase / tolerance) — the "custom identity
    removal" case architecture.md calls out.
  - RemoveDiagonalGatesBeforeMeasure: drops diagonal gates that occur
    immediately before a measurement, since they can't affect the
    measured probabilities.
"""

from qiskit.circuit import QuantumCircuit
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import (
    RemoveDiagonalGatesBeforeMeasure,
    RemoveIdentityEquivalent,
)


def remove_redundant_gates(circuit: QuantumCircuit) -> QuantumCircuit:
    """Remove gates from `circuit` that have no measurable effect.

    Args:
        circuit: qiskit.circuit.QuantumCircuit to optimize.

    Returns:
        A new QuantumCircuit with redundant gates removed.
    """
    pass_manager = PassManager(
        [
            RemoveDiagonalGatesBeforeMeasure(),
            RemoveIdentityEquivalent(),
        ]
    )
    return pass_manager.run(circuit)
