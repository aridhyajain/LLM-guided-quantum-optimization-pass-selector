import time
from qiskit import QuantumCircuit

from metrics import calculate_metrics


def get_circuit_metrics(circuit):
    """
    Extract important metrics from a quantum circuit.

    Inputs:
        circuit (QuantumCircuit): Quantum circuit to analyze.

    Output:
        dict: Gate count, circuit depth, and CNOT count.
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


def run_benchmark(original_circuit, optimized_circuit, method_name):
    """
    Compare an original circuit with an optimized circuit.

    Inputs:
        original_circuit (QuantumCircuit):
            Original quantum circuit.

        optimized_circuit (QuantumCircuit):
            Circuit after optimization.

        method_name (str):
            Name of optimization method.

    Output:
        dict: Benchmark results.
    """

    start_time = time.perf_counter()

    original_metrics = get_circuit_metrics(original_circuit)
    optimized_metrics = get_circuit_metrics(optimized_circuit)

    execution_time = time.perf_counter() - start_time

    improvements = calculate_metrics(
        original_metrics,
        optimized_metrics
    )

    return {
        "method": method_name,
        "original": original_metrics,
        "optimized": optimized_metrics,
        "improvements": improvements,
        "evaluation_time_seconds": execution_time
    }


def print_results(results):
    """
    Display benchmark results in a readable format.

    Input:
        results (dict): Results returned by run_benchmark.

    Output:
        None
    """

    print("\n========== BENCHMARK RESULTS ==========")

    print("Method:", results["method"])

    print("\nOriginal Circuit:")
    print("  Gates:", results["original"]["gate_count"])
    print("  Depth:", results["original"]["depth"])
    print("  CNOTs:", results["original"]["cnot_count"])

    print("\nOptimized Circuit:")
    print("  Gates:", results["optimized"]["gate_count"])
    print("  Depth:", results["optimized"]["depth"])
    print("  CNOTs:", results["optimized"]["cnot_count"])

    print("\nImprovements:")
    print(
        f"  Gate reduction: "
        f"{results['improvements']['gate_reduction_percent']:.2f}%"
    )

    print(
        f"  Depth reduction: "
        f"{results['improvements']['depth_reduction_percent']:.2f}%"
    )

    print(
        f"  CNOT reduction: "
        f"{results['improvements']['cnot_reduction_percent']:.2f}%"
    )

    print(
        f"\nEvaluation time: "
        f"{results['evaluation_time_seconds']:.6f} seconds"
    )


if __name__ == "__main__":

    # Example circuit for testing M3's benchmark system
    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cx(0, 1)

    # Example "optimized" circuit
    optimized = QuantumCircuit(2)

    optimized.h(0)

    results = run_benchmark(
        circuit,
        optimized,
        "Example Optimization"
    )

    print_results(results)