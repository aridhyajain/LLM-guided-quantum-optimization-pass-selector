"""Functional equivalence checking between circuits, up to global phase.

Verifies that an optimized circuit still implements the same unitary as the
circuit it was derived from, using Qiskit's `Operator` comparison. Global
phase differences are expected, not bugs -- P3 (rotation_merging.py) already
documented that its resynthesis can shift global phase while the circuit
remains functionally identical, and P4/P5's template/commutation rewrites
can do the same. `Operator.equiv()` is used specifically because it compares
operators up to global phase; exact matrix equality (`Operator ==` or
`np.allclose` on raw `.data`) would incorrectly flag phase-only differences
as inequivalence.

Scope: this only works for purely unitary circuits (no measurement or
reset), matching every circuit in input/ today. See EquivalenceCheckError.
"""

from typing import Callable, Tuple

from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator


class EquivalenceCheckError(Exception):
    """Raised when two circuits' unitaries cannot be compared.

    Typically means one of the circuits contains a non-unitary operation
    (measurement, reset, or a classically-conditioned gate) that Qiskit's
    `Operator` cannot represent as a matrix.
    """


def circuits_equivalent(
    original: QuantumCircuit,
    optimized: QuantumCircuit,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> bool:
    """Check whether two circuits implement the same unitary, up to global phase.

    Args:
        original: the circuit before optimization.
        optimized: the circuit after optimization (from one pass or a
            whole pipeline run).
        rtol: relative tolerance passed to `Operator.equiv`.
        atol: absolute tolerance passed to `Operator.equiv`.

    Returns:
        True if the two circuits' unitaries match up to global phase
        (and numerical tolerance), False otherwise. Mismatched qubit
        counts short-circuit to False without attempting a comparison.

    Raises:
        EquivalenceCheckError: if either circuit contains a non-unitary
            operation (e.g. measurement or reset) that `Operator` cannot
            represent as a matrix.
    """
    if original.num_qubits != optimized.num_qubits:
        return False

    try:
        original_op = Operator(original)
        optimized_op = Operator(optimized)
    except QiskitError as exc:
        raise EquivalenceCheckError(
            "Cannot compare circuits containing non-unitary operations "
            f"(e.g. measurement or reset) via Operator equivalence: {exc}"
        ) from exc

    return bool(original_op.equiv(optimized_op, rtol=rtol, atol=atol))


def check_pass_equivalence(
    pass_fn: Callable[[QuantumCircuit], QuantumCircuit], circuit: QuantumCircuit
) -> Tuple[bool, QuantumCircuit]:
    """Run a single pass and check whether its output stays equivalent to its input.

    Args:
        pass_fn: a pass callable, e.g. an entry from passes.pass_registry
            (signature `(QuantumCircuit) -> QuantumCircuit`).
        circuit: the circuit to run the pass on.

    Returns:
        (is_equivalent, result_circuit) -- `result_circuit` is `pass_fn`'s
        output, returned alongside the equivalence verdict so callers don't
        need to re-run the pass to get it.

    Raises:
        EquivalenceCheckError: see `circuits_equivalent`.
        Exception: whatever `pass_fn` itself raises, propagated unchanged
            (this function does not catch pass failures -- that is
            optimizer/pass_manager.py's job when running a full sequence).
    """
    result = pass_fn(circuit)
    return circuits_equivalent(circuit, result), result


def check_pipeline_equivalence(original: QuantumCircuit, final: QuantumCircuit) -> bool:
    """Check equivalence between a circuit and the end result of a full pass pipeline.

    Identical logic to `circuits_equivalent`; kept as a separate name so
    call sites can express intent (per-pass vs. whole-pipeline), per
    docs/roadmap.md Phase 2 M1's requirement that equivalence checking be
    "usable both per-pass and on the full pipeline output."

    Args:
        original: the circuit before any passes ran.
        final: the circuit after the full validated pass sequence ran
            (e.g. optimizer/pass_manager.py's PassManager.run() output).

    Returns:
        True if `original` and `final` are equivalent up to global phase.

    Raises:
        EquivalenceCheckError: see `circuits_equivalent`.
    """
    return circuits_equivalent(original, final)
