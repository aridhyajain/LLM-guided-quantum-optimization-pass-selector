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

    def test_prompt_handles_arbitrary_future_features(self):
        """Prompt gracefully handles rich feature dictionaries (Phase 2 readiness)."""
        rich_features = {
            "qubits": 5,
            "gate_count": 42,
            "circuit_depth": 18,
            "cnot_count": 12,
            "inverse_pair_count": 4,
            "rotation_count": 8,
            "parallelism_ratio": 0.65,
            "gate_histogram": {"cx": 12, "rz": 8, "h": 10, "x": 12},
        }
        prompt = build_prompt(rich_features)

        self.assertIn('"cnot_count": 12', prompt)
        self.assertIn('"inverse_pair_count": 4', prompt)
        self.assertIn('"gate_histogram"', prompt)

    def test_system_prompt_content(self):
        """SYSTEM_PROMPT is a non-empty string defining planner persona."""
        self.assertIsInstance(SYSTEM_PROMPT, str)
        self.assertTrue(len(SYSTEM_PROMPT) > 0)
        self.assertIn("pass-ordering planner", SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
