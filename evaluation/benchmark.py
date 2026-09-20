"""Benchmarking utilities for quantum circuit optimization."""

import time

from qiskit import QuantumCircuit

from evaluation.metrics import calculate_metrics, circuit_metrics


def run_benchmark(original_circuit, optimized_circuit, method_name):
    """
    Compare an original circuit with an optimized circuit.

    Inputs:
        original_circuit (QuantumCircuit):
            Original quantum circuit.

        optimized_circuit (QuantumCircuit):
            Circuit after optimization.

        method_name (str):
            Name of the optimization method.

    Output:
        dict:
            Benchmark results.
    """

    start_time = time.perf_counter()

    original_metrics = circuit_metrics(original_circuit)
    optimized_metrics = circuit_metrics(optimized_circuit)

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
        results (dict):
            Results returned by run_benchmark.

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

    circuit = QuantumCircuit(2)

    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cx(0, 1)

    optimized = QuantumCircuit(2)

    optimized.h(0)

    results = run_benchmark(
        circuit,
        optimized,
        "Example Optimization"
    )

    print_results(results)