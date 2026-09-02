def calculate_reduction(original, optimized):
    """
    Calculate percentage reduction from original to optimized value.

    Inputs:
        original (int/float): Original value.
        optimized (int/float): Optimized value.

    Output:
        float: Percentage reduction.
    """
    if original == 0:
        return 0.0

    return ((original - optimized) / original) * 100


def calculate_metrics(original_metrics, optimized_metrics):
    """
    Compare original and optimized circuit metrics.

    Inputs:
        original_metrics (dict): Metrics of the original circuit.
        optimized_metrics (dict): Metrics of the optimized circuit.

    Output:
        dict: Percentage improvements.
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
