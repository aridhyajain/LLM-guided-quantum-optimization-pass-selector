"""Extract measurable structural features from a quantum circuit."""

def extract_features(circuit):
    # TODO: implement using Qiskit.
    return {
        "qubits": circuit.num_qubits,
        "gate_count": len(circuit.data),
        "circuit_depth": circuit.depth(),
    }
