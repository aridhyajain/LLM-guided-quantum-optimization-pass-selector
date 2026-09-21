"""P5: Circuit Depth Reduction.

Wraps three existing Qiskit passes run in sequence rather than
reimplementing block collection/resynthesis by hand (per
docs/architecture.md):
  - Collect2qBlocks: finds maximal runs of gates confined to the same
    qubit pair (including any interleaved 1-qubit gates on those qubits)
    and groups each run into a "block."
  - ConsolidateBlocks: computes each block's net unitary and replaces the
    whole block with a single opaque `unitary` instruction.
  - UnitarySynthesis(basis_gates=["u3", "cx"]): decomposes each
    consolidated unitary back into real basis gates (an arbitrary 2-qubit
    unitary needs at most 3 CX gates via the KAK/Cartan decomposition,
    often fewer), rather than leaving an opaque `unitary` object in the
    output circuit.

This block-consolidation approach reduces depth by re-synthesizing a
whole run of gates into its minimal-CX-count equivalent, regardless of
whether any of the original gates were exact inverses of each other. That
is a meaningfully different (and more general) mechanism than a
cancellation pass. An earlier version of P5 wrapped
`CommutativeCancellation` instead; it was replaced because it does not
reliably reduce depth — see docs/reference/passes/depth_reduction.txt for
the concrete before/after evidence (a circuit where it left depth
completely unchanged, 7 -> 7, while still reducing gate count).

The `basis_gates=["u3", "cx"]` choice is a hardware-agnostic universal
basis (any single-qubit unitary + CX generates all of SU(2^n)), matching
the rest of this project's approach of not targeting a specific backend
or Target.
"""

from qiskit.circuit import QuantumCircuit
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import Collect2qBlocks, ConsolidateBlocks, UnitarySynthesis

_DEPTH_REDUCTION_BASIS = ["u3", "cx"]


def reduce_circuit_depth(circuit: QuantumCircuit) -> QuantumCircuit:
    """Reduce `circuit`'s depth by consolidating same-qubit-pair gate runs
    into single blocks and re-synthesizing each block into its minimal
    equivalent over a `["u3", "cx"]` basis.

    Args:
        circuit: qiskit.circuit.QuantumCircuit to optimize.

    Returns:
        A new QuantumCircuit with consolidated/re-synthesized blocks,
        expressed in real (non-opaque) basis gates.
    """
    pass_manager = PassManager(
        [
            Collect2qBlocks(),
            ConsolidateBlocks(),
            UnitarySynthesis(basis_gates=_DEPTH_REDUCTION_BASIS),
        ]
    )
    return pass_manager.run(circuit)
