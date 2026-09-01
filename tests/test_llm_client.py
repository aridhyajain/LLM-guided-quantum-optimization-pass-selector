"""Unit tests for OpenAI client, retry logic, and fallback mechanism (llm/client.py)."""

import json
import os
import unittest
from unittest.mock import MagicMock, patch

from llm.client import (
    BASELINE_SEQUENCE,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    LLMClient,
    get_baseline_fallback,
    select_passes,
)


class MockChatMessage:
    """Mock message container mirroring openai API chat completion message."""

    def __init__(self, content: str):
        self.content = content


class MockChatChoice:
    """Mock choice container mirroring openai API chat completion choice."""

    def __init__(self, content: str):
        self.message = MockChatMessage(content)


class MockChatCompletionResponse:
    """Mock response container mirroring openai API chat completion return."""

    def __init__(self, content: str):
        self.choices = [MockChatChoice(content)]


class MockOpenAIClient:
    """Mock client simulating OpenAI completions with programmed responses or errors."""

    def __init__(self, side_effects):
        self.side_effects = list(side_effects)
        self.call_count = 0
        self.last_kwargs = {}
        self.all_kwargs = []
        self.chat = MagicMock()
        self.chat.completions = MagicMock()
        self.chat.completions.create = self._create

    def _create(self, *args, **kwargs):
        self.call_count += 1
        self.last_kwargs = dict(kwargs)
        self.all_kwargs.append(dict(kwargs))
        if not self.side_effects:
            raise RuntimeError("No more side effects configured in mock client.")
        effect = self.side_effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return MockChatCompletionResponse(effect)


class TestLLMClient(unittest.TestCase):
    """Test suite for LLMClient retry logic, error handling, and baseline fallback."""

    def setUp(self):
        self.features = {"qubits": 2, "gate_count": 6, "circuit_depth": 4}

    # ---------------------------------------------------------
    # Test 1: Valid response on Attempt 1
    # ---------------------------------------------------------
    def test_valid_response_accepted_first_attempt(self):
        """Test valid LLM response on attempt 1 is accepted with 0 retries."""
        valid_json = json.dumps({
            "sequence": ["P2", "P3"],
            "reasoning": {
                "P2": "Inverse pairs detected.",
                "P3": "Consecutive rotations detected.",
            },
        })
        mock_client = MockOpenAIClient([valid_json])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(result["sequence"], ["P2", "P3"])
        self.assertEqual(result["source"], "llm")
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(mock_client.call_count, 1)

    # ---------------------------------------------------------
    # Test 2: Retry succeeds on Attempt 2
    # ---------------------------------------------------------
    def test_retry_succeeds_on_second_attempt(self):
        """First attempt invalid, second attempt valid -> second response accepted, no fallback."""
        invalid_first = "Not valid JSON"
        valid_second = json.dumps({
            "sequence": ["P2", "P3"],
            "reasoning": {
                "P2": "Inverse pairs detected on retry.",
                "P3": "Rotations detected on retry.",
            },
        })
        mock_client = MockOpenAIClient([invalid_first, valid_second])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(result["sequence"], ["P2", "P3"])
        self.assertEqual(result["source"], "llm")
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(mock_client.call_count, 2)

    # ---------------------------------------------------------
    # Test 3: Both attempts fail validation -> Baseline fallback
    # ---------------------------------------------------------
    def test_both_attempts_invalid_triggers_baseline_fallback(self):
        """Both attempts invalid -> baseline fallback returned deterministically."""
        invalid_first = json.dumps({"sequence": ["P99"], "reasoning": {"P99": "Bad"}})
        invalid_second = json.dumps({"sequence": [], "reasoning": {}})
        mock_client = MockOpenAIClient([invalid_first, invalid_second])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(result["sequence"], BASELINE_SEQUENCE)
        self.assertEqual(result["source"], "baseline_fallback")
        self.assertIn("fallback_reason", result)
        self.assertEqual(mock_client.call_count, 2)

    # ---------------------------------------------------------
    # Test 4: API exception on Attempt 1, Retry succeeds
    # ---------------------------------------------------------
    def test_api_exception_retry_succeeds(self):
        """API exception on attempt 1, successful call on attempt 2 -> accepted."""
        valid_second = json.dumps({
            "sequence": ["P1", "P5"],
            "reasoning": {
                "P1": "Redundant gate removal.",
                "P5": "Parallelize independent gates.",
            },
        })
        mock_client = MockOpenAIClient([RuntimeError("Network timeout"), valid_second])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(result["sequence"], ["P1", "P5"])
        self.assertEqual(result["source"], "llm")
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(mock_client.call_count, 2)

    # ---------------------------------------------------------
    # Test 5: API exception on both attempts -> Baseline fallback
    # ---------------------------------------------------------
    def test_api_exception_both_attempts_falls_back(self):
        """Persistent API exceptions on both attempts trigger fallback without crashing."""
        mock_client = MockOpenAIClient([
            ConnectionError("Server unreachable"),
            ConnectionError("Server unreachable again"),
        ])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(result["sequence"], BASELINE_SEQUENCE)
        self.assertEqual(result["source"], "baseline_fallback")
        self.assertEqual(mock_client.call_count, 2)

    # ---------------------------------------------------------
    # Test 6: Missing API key handling
    # ---------------------------------------------------------
    def test_missing_api_key_falls_back_gracefully(self):
        """Missing API key triggers deterministic fallback without crashing."""
        with patch.dict(os.environ, {}, clear=True):
            client = LLMClient(api_key=None)
            result = client.select_passes(self.features)

            self.assertEqual(result["sequence"], BASELINE_SEQUENCE)
            self.assertEqual(result["source"], "baseline_fallback")
            self.assertIn("API key is missing", result["fallback_reason"])

    # ---------------------------------------------------------
    # Test 7: Functional helper select_passes
    # ---------------------------------------------------------
    def test_functional_select_passes(self):
        """Top-level select_passes helper functions correctly with custom mock client."""
        valid_json = json.dumps({
            "sequence": ["P4"],
            "reasoning": {"P4": "Pattern simplification."},
        })
        mock_client = MockOpenAIClient([valid_json])

        result = select_passes(self.features, client=mock_client)

        self.assertEqual(result["sequence"], ["P4"])
        self.assertEqual(result["source"], "llm")

    # ---------------------------------------------------------
    # Test 8: Deterministic baseline fallback structure
    # ---------------------------------------------------------
    def test_baseline_fallback_structure(self):
        """get_baseline_fallback returns complete schema for all 6 passes."""
        fallback = get_baseline_fallback("Test reason")
        self.assertEqual(fallback["sequence"], ["P1", "P2", "P3", "P4", "P5", "P6"])
        self.assertEqual(fallback["source"], "baseline_fallback")
        self.assertEqual(fallback["fallback_reason"], "Test reason")
        for pass_id in fallback["sequence"]:
            self.assertIn(pass_id, fallback["reasoning"])
            self.assertTrue(len(fallback["reasoning"][pass_id]) > 0)

    # ---------------------------------------------------------
    # Test 9: Temperature and model configuration
    # ---------------------------------------------------------
    def test_client_configuration(self):
        """Client preserves configured model and temperature."""
        client = LLMClient(api_key="test-key", model="gpt-4o", temperature=0.0)
        self.assertEqual(client.model, "gpt-4o")
        self.assertEqual(client.temperature, 0.0)
        self.assertEqual(client.api_key, "test-key")

    # ---------------------------------------------------------
    # Test 10: Temperature propagation end-to-end
    # ---------------------------------------------------------
    def test_select_passes_propagates_custom_temperature(self):
        """select_passes with temperature=0.7 passes 0.7 directly to OpenAI completions.create."""
        valid_json = json.dumps({
            "sequence": ["P1"],
            "reasoning": {"P1": "Redundant pass removal."},
        })
        mock_client = MockOpenAIClient([valid_json])

        result = select_passes(
            self.features,
            client=mock_client,
            temperature=0.7,
        )

        self.assertEqual(result["sequence"], ["P1"])
        self.assertEqual(mock_client.call_count, 1)
        self.assertEqual(mock_client.last_kwargs.get("temperature"), 0.7)

    def test_select_passes_defaults_temperature_to_zero(self):
        """select_passes without explicit temperature defaults to 0.0 in OpenAI create."""
        valid_json = json.dumps({
            "sequence": ["P1"],
            "reasoning": {"P1": "Redundant pass removal."},
        })
        mock_client = MockOpenAIClient([valid_json])

        result = select_passes(self.features, client=mock_client)

        self.assertEqual(result["sequence"], ["P1"])
        self.assertEqual(mock_client.call_count, 1)
        self.assertEqual(mock_client.last_kwargs.get("temperature"), 0.0)


if __name__ == "__main__":
    unittest.main()
