"""Evaluation metrics for optimized quantum circuits."""

def circuit_metrics(circuit):
    # TODO: add robust gate-type and two-qubit counts.
    return {
        "gate_count": len(circuit.data),
        "depth": circuit.depth(),
    }
