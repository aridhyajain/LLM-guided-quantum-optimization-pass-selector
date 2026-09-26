"""Unit tests for determinism experiment and metrics (experiments/determinism.py)."""

import json
import os
import tempfile
import unittest

from experiments.determinism import (
    calculate_determinism_metrics,
    run_determinism_experiment,
)
from tests.test_llm_client import MockGeminiClient


class TestDeterminismExperiment(unittest.TestCase):
    """Test suite for empirical determinism analysis."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.features = {
            "qubits": 2,
            "gate_count": 6,
            "circuit_depth": 4,
            "two_qubit_gate_count": 1,
            "cnot_count": 1,
            "adjacent_inverse_pair_count": 1,
            "consecutive_rotation_count": 1,
            "parallelism_ratio": 1.5,
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_calculate_determinism_metrics_empty(self):
        """Empty sequence list yields safe zero metrics."""
        metrics = calculate_determinism_metrics([])
        self.assertEqual(metrics["number_of_runs"], 0)
        self.assertEqual(metrics["number_of_unique_sequences"], 0)
        self.assertEqual(metrics["exact_match_rate"], 0.0)

    def test_calculate_determinism_metrics_all_identical(self):
        """10 identical sequences yield 1 unique sequence and 1.0 match rate."""
        sequences = [["P2", "P3"]] * 10
        metrics = calculate_determinism_metrics(sequences)

        self.assertEqual(metrics["number_of_runs"], 10)
        self.assertEqual(metrics["number_of_unique_sequences"], 1)
        self.assertEqual(metrics["most_common_sequence"], ["P2", "P3"])
        self.assertEqual(metrics["exact_match_rate"], 1.0)

    def test_calculate_determinism_metrics_divergent(self):
        """Divergent sequences yield correct unique counts and match rate."""
        # 4 times ["P1", "P2"], 1 time ["P2", "P1"]
        sequences = [
            ["P1", "P2"],
            ["P1", "P2"],
            ["P1", "P2"],
            ["P2", "P1"],
            ["P1", "P2"],
        ]
        metrics = calculate_determinism_metrics(sequences)

        self.assertEqual(metrics["number_of_runs"], 5)
        self.assertEqual(metrics["number_of_unique_sequences"], 2)
        self.assertEqual(metrics["most_common_sequence"], ["P1", "P2"])
        self.assertEqual(metrics["exact_match_rate"], 0.8)

    def test_run_determinism_experiment_with_mock_client(self):
        """Run determinism experiment across 5 mocked runs and save results."""
        resp_p2_p3 = json.dumps({
            "sequence": ["P2", "P3"],
            "reasoning": {"P2": "r2", "P3": "r3"},
        })
        resp_p1_p2 = json.dumps({
            "sequence": ["P1", "P2"],
            "reasoning": {"P1": "r1", "P2": "r2"},
        })

        # 4 runs return ["P2", "P3"], 1 run returns ["P1", "P2"]
        mock_responses = [resp_p2_p3, resp_p2_p3, resp_p1_p2, resp_p2_p3, resp_p2_p3]
        mock_client = MockGeminiClient(mock_responses)

        result = run_determinism_experiment(
            features=self.features,
            n_runs=5,
            client=mock_client,
            circuit_id="test_circ",
            save_results=True,
            output_dir=self.temp_dir.name,
        )

        metrics = result["metrics"]
        self.assertEqual(metrics["number_of_runs"], 5)
        self.assertEqual(metrics["number_of_unique_sequences"], 2)
        self.assertEqual(metrics["most_common_sequence"], ["P2", "P3"])
        self.assertEqual(metrics["exact_match_rate"], 0.8)
        self.assertEqual(len(result["runs"]), 5)
        self.assertIn("saved_to", result)
        self.assertTrue(os.path.exists(result["saved_to"]))

    def test_determinism_experiment_propagates_temperature_to_api(self):
        """run_determinism_experiment with temperature=0.5 passes 0.5 to LLM API call."""
        resp = json.dumps({
            "sequence": ["P2", "P3"],
            "reasoning": {"P2": "r2", "P3": "r3"},
        })
        mock_responses = [resp, resp, resp]
        mock_client = MockGeminiClient(mock_responses)

        result = run_determinism_experiment(
            features=self.features,
            n_runs=3,
            client=mock_client,
            temperature=0.5,
            circuit_id="temp_test",
            save_results=False,
        )

        self.assertEqual(result["temperature"], 0.5)
        self.assertEqual(mock_client.call_count, 3)
        for kwargs in mock_client.all_kwargs:
            self.assertEqual(kwargs["config"].temperature, 0.5)


if __name__ == "__main__":
    unittest.main()
