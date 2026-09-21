"""Unit tests for LLM prompt construction (llm/prompt.py)."""

import unittest
from llm.prompt import PASS_CATALOGUE, SYSTEM_PROMPT, build_prompt


class TestLLMPrompt(unittest.TestCase):
    """Test suite for prompt generation."""

    def test_prompt_includes_basic_features(self):
        """Prompt contains supplied basic circuit features."""
        features = {"qubits": 2, "gate_count": 8, "circuit_depth": 5}
        prompt = build_prompt(features)

        self.assertIn('"qubits": 2', prompt)
        self.assertIn('"gate_count": 8', prompt)
        self.assertIn('"circuit_depth": 5', prompt)

    def test_prompt_includes_all_pass_catalogue_entries(self):
        """Prompt includes all passes P1-P6 from PASS_CATALOGUE."""
        features = {"qubits": 3}
        prompt = build_prompt(features)

        for pass_id, pass_name in PASS_CATALOGUE.items():
            self.assertIn(pass_id, prompt)
            self.assertIn(pass_name, prompt)

    def test_prompt_enforces_json_schema_contract(self):
        """Prompt clearly requires the sequence + reasoning JSON output schema."""
        features = {"qubits": 4}
        prompt = build_prompt(features)

        self.assertIn('"sequence"', prompt)
        self.assertIn('"reasoning"', prompt)
        self.assertIn("OUTPUT FORMAT (JSON ONLY)", prompt)

    def test_prompt_includes_safety_and_constraint_rules(self):
        """Prompt specifies constraints against hallucinating passes or modifying circuits."""
        features = {"qubits": 2}
        prompt = build_prompt(features)

        self.assertIn("Do not modify or rewrite the circuit directly", prompt)
        self.assertIn("Do not invent new pass IDs", prompt)
        self.assertIn("Do not include duplicate pass IDs", prompt)
        self.assertIn("do not assume, exaggerate, or invent", prompt)

    def test_prompt_handles_rich_phase2_features_and_evidence(self):
        """Prompt formats Phase 2 feature metrics and explains compiler evidence."""
        rich_features = {
            "qubits": 5,
            "gate_count": 42,
            "circuit_depth": 18,
            "two_qubit_gate_count": 12,
            "cnot_count": 12,
            "gate_type_histogram": {"cx": 12, "rz": 8, "h": 10, "x": 12},
            "adjacent_inverse_pair_count": 4,
            "consecutive_rotation_count": 8,
            "parallelism_ratio": 2.3333,
            "max_same_qubit_pair_block_length": 6,
        }
        prompt = build_prompt(rich_features)

        self.assertIn('"cnot_count": 12', prompt)
        self.assertIn('"adjacent_inverse_pair_count": 4', prompt)
        self.assertIn('"consecutive_rotation_count": 8', prompt)
        self.assertIn('"parallelism_ratio": 2.3333', prompt)
        self.assertIn('"max_same_qubit_pair_block_length": 6', prompt)
        self.assertIn('"gate_type_histogram"', prompt)

        # Check that evidence guidelines are present
        self.assertIn("FEATURE DEFINITIONS & COMPILER EVIDENCE", prompt)
        self.assertIn("P2 (Inverse Gate Cancellation)", prompt)
        self.assertIn("P3 (Rotation Gate Merging)", prompt)
        self.assertIn("P5 (Circuit Depth Reduction)", prompt)
        self.assertIn("max_same_qubit_pair_block_length", prompt)

    def test_prompt_p5_guidance_and_parallelism_ratio_decoupling(self):
        """Prompt links max_same_qubit_pair_block_length to P5 and does not treat parallelism_ratio as direct P5 evidence."""
        features = {
            "qubits": 2,
            "gate_count": 7,
            "circuit_depth": 4,
            "parallelism_ratio": 1.75,
            "max_same_qubit_pair_block_length": 5,
        }
        prompt = build_prompt(features)

        # P5 catalogue check
        self.assertEqual(PASS_CATALOGUE["P5"], "Circuit Depth Reduction")

        # parallelism_ratio is described as general structural metric and not direct P5 evidence
        self.assertIn("parallelism_ratio", prompt)
        self.assertNotIn("relevant for P5", prompt.lower().split("parallelism_ratio")[1].split("max_same_qubit_pair_block_length")[0])
        self.assertIn("not by itself be treated as evidence that p5", prompt.lower())

        # max_same_qubit_pair_block_length is linked to P5 block consolidation and re-synthesis
        self.assertIn("max_same_qubit_pair_block_length", prompt)
        self.assertIn("block collection, consolidation, and re-synthesis", prompt)

    def test_system_prompt_content(self):
        """SYSTEM_PROMPT is a non-empty string defining planner persona."""
        self.assertIsInstance(SYSTEM_PROMPT, str)
        self.assertTrue(len(SYSTEM_PROMPT) > 0)
        self.assertIn("pass-ordering planner", SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
