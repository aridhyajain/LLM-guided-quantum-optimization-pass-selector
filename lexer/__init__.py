"""Intentionally empty.

Per docs/architecture.md ("Key Design Decision: Parsing"), this project does
not hand-roll a lexer for OpenQASM. Qiskit's own qasm2/qasm3 loaders
(wrapped in parser/) already perform lexing internally as part of parsing
QASM source into a qiskit.QuantumCircuit. This folder is kept only so the
package structure still mirrors Compiler Design course terminology
(lexer -> parser -> IR) — it holds no tokenizer implementation and is not
imported by any other module.
"""
