"""P6: Unnecessary Operation Removal.

Wraps two existing Qiskit passes rather than reimplementing "proven no-op"
detection by hand (per docs/architecture.md):
  - RemoveBarriers: barriers are pure compiler scheduling hints with no
    unitary effect, so dropping them never changes what a circuit computes.
  - RemoveResetInZeroState: drops a Reset operation when it is provably
    redundant -- i.e. it is the first operation on that qubit wire, so the
    qubit is already known to be in |0> by Qiskit's default initial-state
    convention, and resetting it again is a no-op.

Deliberately does NOT overlap P1's scope: P1 (RemoveIdentityEquivalent /
RemoveDiagonalGatesBeforeMeasure) only ever looks at a single gate's own
matrix or a gate sitting directly before a measurement. Neither of those
sub-passes considers barriers (which have no matrix at all) or resets
(which are non-unitary and thus outside RemoveIdentityEquivalent's scope
entirely), so P6 adds genuinely new, non-duplicate coverage.
"""

from qiskit.circuit import QuantumCircuit
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import RemoveBarriers, RemoveResetInZeroState


def remove_unnecessary_operations(circuit: QuantumCircuit) -> QuantumCircuit:
    """Remove operations from `circuit` that are provably no-ops.

    Args:
        circuit: qiskit.circuit.QuantumCircuit to optimize.

    Returns:
        A new QuantumCircuit with barriers and redundant leading resets
        removed.
    """
    pass_manager = PassManager([RemoveBarriers(), RemoveResetInZeroState()])
    return pass_manager.run(circuit)
