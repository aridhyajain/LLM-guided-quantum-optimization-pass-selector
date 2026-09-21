"""Thin wrapper over Qiskit's native OpenQASM loader.

Per docs/architecture.md ("Key Design Decision: Parsing"), this project does
NOT hand-roll a lexer/parser for OpenQASM. Qiskit already parses OpenQASM 2.0
natively (`qiskit.qasm2`), producing a `qiskit.QuantumCircuit` directly — that
QuantumCircuit is our Quantum IR (see ir/__init__.py). This module just
exposes small, project-shaped functions around Qiskit's loader so the rest
of the pipeline doesn't need to import `qiskit.qasm2` directly everywhere.
"""

from pathlib import Path

from qiskit import qasm2
from qiskit.circuit import QuantumCircuit


def load_qasm(path) -> QuantumCircuit:
    """Parse an OpenQASM 2.0 file into a QuantumCircuit (our Quantum IR).

    Args:
        path: str or Path to a .qasm file, OpenQASM 2.0 format.

    Returns:
        qiskit.circuit.QuantumCircuit parsed from the file.

    Raises:
        FileNotFoundError: if `path` does not exist.
        qiskit.qasm2.exceptions.QASM2ParseError: if the file is not valid
            OpenQASM 2.0.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"QASM file not found: {path}")
    return qasm2.load(str(path))


def load_qasm_string(qasm_str: str) -> QuantumCircuit:
    """Parse OpenQASM 2.0 source held in a string into a QuantumCircuit.

    Args:
        qasm_str: OpenQASM 2.0 source code.

    Returns:
        qiskit.circuit.QuantumCircuit parsed from the string.

    Raises:
        qiskit.qasm2.exceptions.QASM2ParseError: if the source is not valid
            OpenQASM 2.0.
    """
    return qasm2.loads(qasm_str)
