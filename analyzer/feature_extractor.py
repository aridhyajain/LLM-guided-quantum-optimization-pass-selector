"""Extract measurable structural features from a quantum circuit for LLM pass selection."""

import math
from typing import Any, Dict, List, Set, Tuple

ROTATION_GATES: Set[str] = {
    "rx",
    "ry",
    "rz",
    "u1",
    "u2",
    "u3",
    "p",
    "u",
    "r",
    "phase",
    "t",
    "tdg",
    "s",
    "sdg",
}

SELF_INVERSE_1Q: Set[str] = {"h", "x", "y", "z"}
CONJUGATE_PAIRS_1Q: Set[Tuple[str, str]] = {
    ("s", "sdg"),
    ("sdg", "s"),
    ("t", "tdg"),
    ("tdg", "t"),
}
PARAMETERIZED_ROTATIONS_1Q: Set[str] = {"rx", "ry", "rz", "p", "u1", "phase"}


def _get_op_details(instruction: Any) -> Tuple[str, List[Any], List[Any]]:
    """Extract (op_name, qubits, params) from a Qiskit instruction or tuple."""
    if hasattr(instruction, "operation"):
        op = instruction.operation
        name = getattr(op, "name", "unknown").lower()
        params = list(getattr(op, "params", []))
        qubits = list(getattr(instruction, "qubits", []))
    elif isinstance(instruction, (tuple, list)) and len(instruction) >= 2:
        op = instruction[0]
        name = getattr(op, "name", str(op)).lower()
        params = list(getattr(op, "params", []))
        qubits = list(instruction[1])
    else:
        name = getattr(instruction, "name", "unknown").lower()
        params = list(getattr(instruction, "params", []))
        qubits = list(getattr(instruction, "qubits", []))
    return name, qubits, params


def _is_approx_zero(angle: float, tol: float = 1e-6) -> bool:
    """Check if angle is effectively 0 mod 2*pi."""
    twopi = 2 * math.pi
    rem = abs(angle) % twopi
    return rem < tol or abs(rem - twopi) < tol


def _are_inverse_1q(
    name1: str, params1: List[Any], name2: str, params2: List[Any]
) -> bool:
    """Check if two 1-qubit operations form an inverse pair."""
    # Self-inverse gates (H, X, Y, Z)
    if name1 == name2 and name1 in SELF_INVERSE_1Q:
        return True

    # Fixed conjugate pairs (S/Sdg, T/Tdg)
    if (name1, name2) in CONJUGATE_PAIRS_1Q:
        return True

    # Parameterized rotation inverses (e.g. RZ(theta) and RZ(-theta))
    if (
        name1 == name2
        and name1 in PARAMETERIZED_ROTATIONS_1Q
        and len(params1) >= 1
        and len(params2) >= 1
    ):
        try:
            val1 = float(params1[0])
            val2 = float(params2[0])
            if _is_approx_zero(val1 + val2):
                return True
        except (TypeError, ValueError):
            pass

    return False


def _compute_max_same_qubit_pair_block_length(raw_data: List[Any]) -> int:
    """Calculate maximum length of a contiguous run of operations confined to the same qubit pair.

    A qualifying block consists of contiguous instructions where all touched qubits are
    confined to the same two-qubit set {qA, qB}, and the run contains at least one
    genuine two-qubit operation. Non-gate instructions (barriers, measurements, resets)
    or operations touching different/additional qubits delimit and break candidate blocks.

    Parameters
    ----------
    raw_data : List[Any]
        List of Qiskit circuit instruction data objects.

    Returns
    -------
    int
        Maximum length of a qualifying same-qubit-pair block (0 if none exists).
    """
    # Identify all distinct 2-qubit pairs present in 2-qubit operations
    two_qubit_pairs: Set[frozenset] = set()
    for instruction in raw_data:
        name, qargs, _ = _get_op_details(instruction)
        if name not in ("barrier", "measure", "reset") and len(qargs) == 2:
            q_set = frozenset(qargs)
            if len(q_set) == 2:
                two_qubit_pairs.add(q_set)

    if not two_qubit_pairs:
        return 0

    max_block_length = 0

    for pair in two_qubit_pairs:
        current_length = 0
        has_two_qubit_gate = False
        for instruction in raw_data:
            name, qargs, _ = _get_op_details(instruction)
            if name in ("barrier", "measure", "reset"):
                if has_two_qubit_gate and current_length > max_block_length:
                    max_block_length = current_length
                current_length = 0
                has_two_qubit_gate = False
                continue

            num_qargs = len(qargs)
            if 1 <= num_qargs <= 2 and frozenset(qargs).issubset(pair):
                current_length += 1
                if num_qargs == 2:
                    has_two_qubit_gate = True
            else:
                if has_two_qubit_gate and current_length > max_block_length:
                    max_block_length = current_length
                current_length = 0
                has_two_qubit_gate = False

        if has_two_qubit_gate and current_length > max_block_length:
            max_block_length = current_length

    return int(max_block_length)


def extract_features(circuit: Any) -> Dict[str, Any]:
    """Extract measurable structural features from a Qiskit QuantumCircuit.

    Calculates:
    - qubits: total qubit count
    - gate_count: total operations in circuit data
    - circuit_depth: circuit depth
    - two_qubit_gate_count: count of 2-qubit operations
    - cnot_count: count of CNOT/CX operations
    - gate_type_histogram: dictionary mapping gate name to frequency
    - adjacent_inverse_pair_count: adjacent cancellable inverse pairs per wire
    - consecutive_rotation_count: consecutive 1-qubit rotation operations per wire
    - parallelism_ratio: gate_count / circuit_depth (0.0 if depth == 0); represents average
      operations per depth layer / general gate density (not a direct indicator for P5)
    - max_same_qubit_pair_block_length: maximum length of a contiguous sequence of operations
      confined to the same pair of qubits containing at least one 2-qubit gate (direct structural
      evidence for P5 block consolidation and unitary re-synthesis)

    Parameters
    ----------
    circuit : QuantumCircuit
        A Qiskit QuantumCircuit (or compatible mock circuit).

    Returns
    -------
    dict
        JSON-serializable dictionary of extracted circuit metrics.
    """
    qubits_count = int(getattr(circuit, "num_qubits", 0))
    raw_data = getattr(circuit, "data", [])
    gate_count = int(len(raw_data))

    depth_fn = getattr(circuit, "depth", None)
    if callable(depth_fn):
        try:
            circuit_depth = int(depth_fn())
        except Exception:
            circuit_depth = 0
    else:
        circuit_depth = 0

    two_qubit_count = 0
    cnot_count = 0
    histogram: Dict[str, int] = {}

    # Wire state tracking for structural heuristics
    # Map qubit object or index -> (inst_idx, op_name, qubits_list, params)
    last_op_on_wire: Dict[Any, Tuple[int, str, List[Any], List[Any]]] = {}
    last_was_rotation_on_wire: Dict[Any, bool] = {}

    adjacent_inverse_pairs = 0
    consecutive_rotations = 0

    for idx, instruction in enumerate(raw_data):
        name, qargs, params = _get_op_details(instruction)

        # Update histogram
        histogram[name] = histogram.get(name, 0) + 1

        # Multi-qubit checks
        num_qargs = len(qargs)
        if num_qargs == 2:
            two_qubit_count += 1
            if name in ("cx", "cnot"):
                cnot_count += 1

        # ----------------------------------------------------
        # 1. Adjacent Inverse Pair Detection
        # ----------------------------------------------------
        if num_qargs == 1:
            q = qargs[0]
            if q in last_op_on_wire and last_op_on_wire[q] is not None:
                prev_idx, prev_name, prev_qargs, prev_params = last_op_on_wire[q]
                if len(prev_qargs) == 1 and _are_inverse_1q(
                    prev_name, prev_params, name, params
                ):
                    adjacent_inverse_pairs += 1
                    last_op_on_wire[q] = None  # Consume both gates
                else:
                    last_op_on_wire[q] = (idx, name, qargs, params)
            else:
                last_op_on_wire[q] = (idx, name, qargs, params)

        elif num_qargs == 2:
            q0, q1 = qargs[0], qargs[1]
            prev0 = last_op_on_wire.get(q0)
            prev1 = last_op_on_wire.get(q1)

            # Check if previous operation on both wires was the exact same 2-qubit instruction
            if (
                prev0 is not None
                and prev1 is not None
                and prev0[0] == prev1[0]  # Same instruction idx
            ):
                prev_idx, prev_name, prev_qargs, prev_params = prev0
                if (
                    name in ("cx", "cnot")
                    and prev_name in ("cx", "cnot")
                    and prev_qargs == qargs  # Same control & target
                ):
                    adjacent_inverse_pairs += 1
                    last_op_on_wire[q0] = None
                    last_op_on_wire[q1] = None
                elif (
                    name == "swap"
                    and prev_name == "swap"
                    and set(prev_qargs) == set(qargs)
                ):
                    adjacent_inverse_pairs += 1
                    last_op_on_wire[q0] = None
                    last_op_on_wire[q1] = None
                else:
                    last_op_on_wire[q0] = (idx, name, qargs, params)
                    last_op_on_wire[q1] = (idx, name, qargs, params)
            else:
                last_op_on_wire[q0] = (idx, name, qargs, params)
                last_op_on_wire[q1] = (idx, name, qargs, params)

        else:
            for q in qargs:
                last_op_on_wire[q] = (idx, name, qargs, params)

        # ----------------------------------------------------
        # 2. Consecutive Rotation Detection
        # ----------------------------------------------------
        if num_qargs == 1:
            q = qargs[0]
            if name in ROTATION_GATES:
                if last_was_rotation_on_wire.get(q, False):
                    consecutive_rotations += 1
                last_was_rotation_on_wire[q] = True
            else:
                last_was_rotation_on_wire[q] = False
        else:
            for q in qargs:
                last_was_rotation_on_wire[q] = False

    # Calculate parallelism ratio
    if circuit_depth > 0:
        parallelism_ratio = round(float(gate_count) / float(circuit_depth), 4)
    else:
        parallelism_ratio = 0.0

    # Calculate maximum same-qubit-pair block length
    max_same_qubit_pair_block_length = _compute_max_same_qubit_pair_block_length(
        raw_data
    )

    return {
        "qubits": qubits_count,
        "gate_count": gate_count,
        "circuit_depth": circuit_depth,
        "two_qubit_gate_count": two_qubit_count,
        "cnot_count": cnot_count,
        "gate_type_histogram": dict(sorted(histogram.items())),
        "adjacent_inverse_pair_count": adjacent_inverse_pairs,
        "consecutive_rotation_count": consecutive_rotations,
        "parallelism_ratio": parallelism_ratio,
        "max_same_qubit_pair_block_length": max_same_qubit_pair_block_length,
    }
