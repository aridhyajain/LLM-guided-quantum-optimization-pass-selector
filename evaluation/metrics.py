"""Evaluation metrics for optimized quantum circuits."""


def circuit_metrics(circuit):
    """
    Extract important metrics from a quantum circuit.

    Inputs:
        circuit (QuantumCircuit):
            Quantum circuit to analyze.

    Output:
        dict:
            Gate count, circuit depth, and CNOT count.
    """

    gate_count = circuit.size()
    depth = circuit.depth()

    cnot_count = 0

    for instruction in circuit.data:
        operation = instruction.operation

        if operation.name == "cx":
            cnot_count += 1

    return {
        "gate_count": gate_count,
        "depth": depth,
        "cnot_count": cnot_count
    }


def calculate_reduction(original, optimized):
    """
    Calculate percentage reduction from original to optimized value.

    Inputs:
        original (int/float):
            Original metric value.

        optimized (int/float):
            Optimized metric value.

    Output:
        float:
            Percentage reduction.
    """

    if original == 0:
        return 0.0

    return ((original - optimized) / original) * 100


def calculate_metrics(original_metrics, optimized_metrics):
    """
    Compare original and optimized circuit metrics.

    Inputs:
        original_metrics (dict):
            Metrics of the original circuit.

        optimized_metrics (dict):
            Metrics of the optimized circuit.

    Output:
        dict:
            Percentage improvements in gate count,
            circuit depth, and CNOT count.
    """

    return {
        "gate_reduction_percent": calculate_reduction(
            original_metrics["gate_count"],
            optimized_metrics["gate_count"]
        ),

        "depth_reduction_percent": calculate_reduction(
            original_metrics["depth"],
            optimized_metrics["depth"]
        ),

        "cnot_reduction_percent": calculate_reduction(
            original_metrics["cnot_count"],
            optimized_metrics["cnot_count"]
        )
    }