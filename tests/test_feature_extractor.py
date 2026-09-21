"""Unit tests for circuit feature extractor (analyzer/feature_extractor.py)."""

import json
import math
import unittest
from qiskit import QuantumCircuit
from analyzer.feature_extractor import extract_features


class TestFeatureExtractor(unittest.TestCase):
    """Test suite for Phase 2 circuit feature extraction."""

    def test_empty_circuit(self):
        """Empty circuit yields zero counts and safe zero parallelism ratio."""
        qc = QuantumCircuit(3)
        features = extract_features(qc)

        self.assertEqual(features["qubits"], 3)
        self.assertEqual(features["gate_count"], 0)
        self.assertEqual(features["circuit_depth"], 0)
        self.assertEqual(features["two_qubit_gate_count"], 0)
        self.assertEqual(features["cnot_count"], 0)
        self.assertEqual(features["gate_type_histogram"], {})
        self.assertEqual(features["adjacent_inverse_pair_count"], 0)
        self.assertEqual(features["consecutive_rotation_count"], 0)
        self.assertEqual(features["parallelism_ratio"], 0.0)
        self.assertEqual(features["max_same_qubit_pair_block_length"], 0)

    def test_two_qubit_and_cnot_counts(self):
        """Circuit with CX and CZ operations correctly counts multi-qubit gates."""
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.cz(0, 2)

        features = extract_features(qc)

        self.assertEqual(features["qubits"], 3)
        self.assertEqual(features["gate_count"], 4)
        self.assertEqual(features["two_qubit_gate_count"], 3)
        self.assertEqual(features["cnot_count"], 2)
        self.assertEqual(features["gate_type_histogram"]["cx"], 2)
        self.assertEqual(features["gate_type_histogram"]["cz"], 1)
        self.assertEqual(features["gate_type_histogram"]["h"], 1)

    def test_adjacent_inverse_pairs_self_inverse(self):
        """Adjacent self-inverse gates (H-H, X-X, CX-CX) are counted."""
        qc = QuantumCircuit(2)
        # 1-qubit self-inverses on q[0]
        qc.h(0)
        qc.h(0)
        # 1-qubit self-inverses on q[1]
        qc.x(1)
        qc.x(1)
        # 2-qubit self-inverse on (q[0], q[1])
        qc.cx(0, 1)
        qc.cx(0, 1)

        features = extract_features(qc)

        self.assertEqual(features["adjacent_inverse_pair_count"], 3)

    def test_adjacent_inverse_pairs_parameterized_rotations(self):
        """Adjacent parameterized rotation inverses (RZ(theta) followed by RZ(-theta)) are counted."""
        qc = QuantumCircuit(1)
        qc.rz(0.5, 0)
        qc.rz(-0.5, 0)

        features = extract_features(qc)

        self.assertEqual(features["adjacent_inverse_pair_count"], 1)

    def test_consecutive_rotation_count(self):
        """Consecutive 1-qubit rotation operations on the same wire are counted."""
        qc = QuantumCircuit(2)
        # Chain of 3 rotations on q[0] -> 2 consecutive transition opportunities
        qc.rx(0.2, 0)
        qc.ry(0.4, 0)
        qc.rz(0.6, 0)

        # Single rotation on q[1] -> 0 consecutive
        qc.rz(0.1, 1)

        features = extract_features(qc)

        self.assertEqual(features["consecutive_rotation_count"], 2)

    def test_parallelism_ratio_calculation(self):
        """Parallelism ratio matches gate_count / depth."""
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.x(1)
        # Both gates are executed in parallel at depth 1
        features = extract_features(qc)

        self.assertEqual(features["gate_count"], 2)
        self.assertEqual(features["circuit_depth"], 1)
        self.assertEqual(features["parallelism_ratio"], 2.0)

    def test_max_same_qubit_pair_block_length_case1_long_block(self):
        """Case 1: Long contiguous run of operations confined to same qubit pair."""
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        qc.rz(0.3, 1)
        qc.cx(0, 1)
        qc.rx(0.2, 0)
        qc.cx(0, 1)
        qc.ry(0.4, 1)
        qc.cx(0, 1)

        features = extract_features(qc)
        self.assertEqual(features["max_same_qubit_pair_block_length"], 7)

    def test_max_same_qubit_pair_block_length_case2_interrupted_block(self):
        """Case 2: Operation on a 3rd qubit interrupts and breaks candidate pair block."""
        qc = QuantumCircuit(3)
        qc.cx(0, 1)
        qc.rz(0.3, 0)
        qc.cx(0, 1)
        qc.x(2)  # Interruption on q2
        qc.cx(0, 1)
        qc.ry(0.4, 1)

        features = extract_features(qc)
        self.assertEqual(features["max_same_qubit_pair_block_length"], 3)

    def test_max_same_qubit_pair_block_length_case3_no_two_qubit_gates(self):
        """Case 3: Circuit with only single-qubit gates yields 0."""
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.x(1)
        qc.rz(0.5, 0)

        features = extract_features(qc)
        self.assertEqual(features["max_same_qubit_pair_block_length"], 0)

    def test_max_same_qubit_pair_block_length_case4_multiple_pairs(self):
        """Case 4: Identifies the maximum length across multiple distinct qubit pairs."""
        qc = QuantumCircuit(4)
        qc.cx(0, 1)
        qc.cx(0, 1)
        qc.cx(2, 3)
        qc.cx(2, 3)
        qc.cx(2, 3)

        features = extract_features(qc)
        self.assertEqual(features["max_same_qubit_pair_block_length"], 3)

    def test_max_same_qubit_pair_block_length_case5_isolated_two_qubit_gate(self):
        """Case 5: Single isolated two-qubit gate produces length 1."""
        qc = QuantumCircuit(2)
        qc.cx(0, 1)

        features = extract_features(qc)
        self.assertEqual(features["max_same_qubit_pair_block_length"], 1)

    def test_max_same_qubit_pair_block_length_case6_barrier_interruption(self):
        """Case 6: Barrier directive breaks contiguous candidate blocks."""
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        qc.rz(0.5, 0)
        qc.barrier()
        qc.cx(0, 1)

        features = extract_features(qc)
        self.assertEqual(features["max_same_qubit_pair_block_length"], 2)

    def test_feature_dictionary_keys_preserved(self):
        """Extracted features dictionary contains all 10 expected keys."""
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        features = extract_features(qc)

        expected_keys = {
            "qubits",
            "gate_count",
            "circuit_depth",
            "two_qubit_gate_count",
            "cnot_count",
            "gate_type_histogram",
            "adjacent_inverse_pair_count",
            "consecutive_rotation_count",
            "parallelism_ratio",
            "max_same_qubit_pair_block_length",
        }
        self.assertEqual(set(features.keys()), expected_keys)

    def test_json_serializability(self):
        """Extracted feature dictionary must be completely JSON-serializable."""
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        qc.rz(math.pi / 4, 1)

        features = extract_features(qc)

        try:
            serialized = json.dumps(features)
            self.assertIsInstance(serialized, str)
            deserialized = json.loads(serialized)
            self.assertEqual(deserialized["qubits"], 2)
            self.assertIn("max_same_qubit_pair_block_length", deserialized)
        except Exception as e:
            self.fail(f"Features dictionary failed JSON serialization: {e}")


if __name__ == "__main__":
    unittest.main()
