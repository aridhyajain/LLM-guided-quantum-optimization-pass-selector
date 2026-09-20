"""P4: Gate Pattern Simplification.

Wraps Qiskit's built-in TemplateOptimization pass rather than reimplementing
structural pattern matching by hand (per docs/architecture.md). Unlike P1-P3,
which each target one specific, narrow rewrite rule, TemplateOptimization
matches the circuit against a library of larger "template" circuits (gate
sequences that are individually proven to implement the identity) and
substitutes a cheaper equivalent wherever a match is found.

Only the 3-5 qubit NCT (NOT/CNOT/Toffoli) templates are used here
(`template_nct_4a_*`, `template_nct_4b_*`) -- the trivial 2-qubit ones
(`template_nct_2a_*`, e.g. plain X;X or CX;CX) are deliberately excluded
because they just re-detect the same adjacent self-inverse pairs P2
(InverseCancellation) already handles; including them would make P4 a
partial duplicate of P2 rather than adding new coverage. The included
templates catch multi-gate CX/CCX identities spanning 3+ qubits that none
of P1/P2/P3/P5/P6 can see (not adjacent pairs, not single-gate identities,
not a 1-qubit resynthesis, not commutation-based cancellation of self-
inverse gates around a shared qubit).
"""

from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library.templates.nct import (
    template_nct_4a_1,
    template_nct_4a_2,
    template_nct_4a_3,
    template_nct_4b_1,
    template_nct_4b_2,
)
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import TemplateOptimization

_NCT_TEMPLATES = [
    template_nct_4a_1(),
    template_nct_4a_2(),
    template_nct_4a_3(),
    template_nct_4b_1(),
    template_nct_4b_2(),
]


def simplify_gate_patterns(circuit: QuantumCircuit) -> QuantumCircuit:
    """Rewrite structural gate patterns in `circuit` matched against a
    library of Qiskit's NCT (NOT/CNOT/Toffoli) identity templates.

    Templates that need more qubits than `circuit` has are skipped
    automatically by TemplateOptimization (a no-op for e.g. a 2-qubit
    circuit, since every template here needs 3+ qubits).

    Args:
        circuit: qiskit.circuit.QuantumCircuit to optimize.

    Returns:
        A new QuantumCircuit with matched patterns substituted.
    """
    pass_manager = PassManager([TemplateOptimization(template_list=_NCT_TEMPLATES)])
    return pass_manager.run(circuit)
