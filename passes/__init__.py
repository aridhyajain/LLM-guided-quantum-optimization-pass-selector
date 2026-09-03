"""Optimization pass registry.

Exposes `pass_registry`, mapping pass ID -> callable(circuit) -> circuit,
for use by optimizer/pass_manager.py's PassManager. Each pass wraps an
existing Qiskit transpiler pass rather than reimplementing gate-level
logic by hand (per docs/architecture.md).
"""

from .redundant_gate_removal import remove_redundant_gates
from .inverse_cancellation import cancel_inverse_gates
from .rotation_merging import merge_rotation_gates

pass_registry = {
    "P1": remove_redundant_gates,
    "P2": cancel_inverse_gates,
    "P3": merge_rotation_gates,
}
