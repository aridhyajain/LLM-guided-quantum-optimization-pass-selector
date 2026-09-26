"""Unit tests for Gemini client, retry logic, and fallback mechanism (llm/client.py)."""

import json
import os
import unittest
from unittest.mock import MagicMock, patch

from google.genai import errors as genai_errors
from google.genai import types

from llm.client import (
    BASELINE_REASONING,
    BASELINE_SEQUENCE,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    LLMClient,
    build_response_schema,
    get_baseline_fallback,
    select_passes,
)
from llm.prompt import PASS_CATALOGUE, SYSTEM_PROMPT


class MockGenerateContentResponse:
    """Mock response mirroring google.genai GenerateContentResponse (only .text is used)."""

    def __init__(self, text):
        self.text = text


class MockGeminiClient:
    """Mock google.genai.Client simulating models.generate_content with programmed responses or errors.

    Each side effect is either an Exception (raised), a str (returned as
    response.text), or None (response.text is None, as when Gemini returns no
    text part, e.g. a safety block).
    """

    def __init__(self, side_effects):
        self.side_effects = list(side_effects)
        self.call_count = 0
        self.last_kwargs = {}
        self.all_kwargs = []
        self.models = MagicMock()
        self.models.generate_content = self._generate_content

    def _generate_content(self, *args, **kwargs):
        self.call_count += 1
        self.last_kwargs = dict(kwargs)
        self.all_kwargs.append(dict(kwargs))
        if not self.side_effects:
            raise RuntimeError("No more side effects configured in mock client.")
        effect = self.side_effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return MockGenerateContentResponse(effect)


def _gemini_error(cls, code, status, message):
    """Build a real google.genai.errors exception the way the SDK does from an HTTP error body."""
    return cls(code, {"error": {"code": code, "message": message, "status": status}})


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
        mock_client = MockGeminiClient([valid_json])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(result["sequence"], ["P2", "P3"])
        self.assertEqual(
            result["reasoning"],
            {
                "P2": "Inverse pairs detected.",
                "P3": "Consecutive rotations detected.",
            },
        )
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
        mock_client = MockGeminiClient([invalid_first, valid_second])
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
        mock_client = MockGeminiClient([invalid_first, invalid_second])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(result["sequence"], BASELINE_SEQUENCE)
        self.assertEqual(result["source"], "baseline_fallback")
        self.assertIn("fallback_reason", result)
        self.assertEqual(mock_client.call_count, 2)

    def test_bad_json_then_unknown_pass_id_falls_back(self):
        """Malformed JSON on attempt 1 triggers a retry; unknown pass ID on attempt 2 -> fallback."""
        bad_json = '{"sequence": ["P1", broken'
        unknown_pass = json.dumps({"sequence": ["P7"], "reasoning": {"P7": "Not a real pass."}})
        mock_client = MockGeminiClient([bad_json, unknown_pass])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(mock_client.call_count, 2)
        self.assertEqual(result["sequence"], BASELINE_SEQUENCE)
        self.assertEqual(result["reasoning"], BASELINE_REASONING)
        self.assertEqual(result["source"], "baseline_fallback")
        self.assertIn("Unknown pass ID", result["fallback_reason"])

    def test_empty_response_text_triggers_retry(self):
        """response.text of None (e.g. safety-blocked candidate) is treated as invalid and retried."""
        valid_second = json.dumps({
            "sequence": ["P6"],
            "reasoning": {"P6": "Barriers present."},
        })
        mock_client = MockGeminiClient([None, valid_second])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(result["sequence"], ["P6"])
        self.assertEqual(result["source"], "llm")
        self.assertEqual(result["attempts"], 2)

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
        mock_client = MockGeminiClient([RuntimeError("Network timeout"), valid_second])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(result["sequence"], ["P1", "P5"])
        self.assertEqual(result["source"], "llm")
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(mock_client.call_count, 2)

    def test_gemini_server_error_retry_succeeds(self):
        """google.genai ServerError (503) on attempt 1, valid response on attempt 2 -> accepted."""
        valid_second = json.dumps({
            "sequence": ["P2"],
            "reasoning": {"P2": "Adjacent inverse pairs detected."},
        })
        mock_client = MockGeminiClient([
            _gemini_error(genai_errors.ServerError, 503, "UNAVAILABLE", "The model is overloaded."),
            valid_second,
        ])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(result["sequence"], ["P2"])
        self.assertEqual(result["source"], "llm")
        self.assertEqual(result["attempts"], 2)

    # ---------------------------------------------------------
    # Test 5: API exception on both attempts -> Baseline fallback
    # ---------------------------------------------------------
    def test_api_exception_both_attempts_falls_back(self):
        """Persistent API exceptions on both attempts trigger fallback without crashing."""
        mock_client = MockGeminiClient([
            ConnectionError("Server unreachable"),
            ConnectionError("Server unreachable again"),
        ])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(result["sequence"], BASELINE_SEQUENCE)
        self.assertEqual(result["source"], "baseline_fallback")
        self.assertEqual(mock_client.call_count, 2)

    def test_gemini_client_error_both_attempts_falls_back(self):
        """google.genai ClientError (429 rate limit) on both attempts -> fallback, reason names the HTTP code."""
        mock_client = MockGeminiClient([
            _gemini_error(genai_errors.ClientError, 429, "RESOURCE_EXHAUSTED", "Quota exceeded."),
            _gemini_error(genai_errors.ClientError, 429, "RESOURCE_EXHAUSTED", "Quota exceeded."),
        ])
        client = LLMClient(client=mock_client)

        result = client.select_passes(self.features)

        self.assertEqual(mock_client.call_count, 2)
        self.assertEqual(result["sequence"], BASELINE_SEQUENCE)
        self.assertEqual(result["source"], "baseline_fallback")
        self.assertIn("Gemini API error (HTTP 429)", result["fallback_reason"])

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

    def test_api_key_read_from_gemini_env_var(self):
        """api_key=None falls back to the GEMINI_API_KEY environment variable."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": "env-test-key"}, clear=True):
            client = LLMClient(api_key=None)
            self.assertEqual(client.api_key, "env-test-key")

    # ---------------------------------------------------------
    # Test 7: Functional helper select_passes
    # ---------------------------------------------------------
    def test_functional_select_passes(self):
        """Top-level select_passes helper functions correctly with custom mock client."""
        valid_json = json.dumps({
            "sequence": ["P4"],
            "reasoning": {"P4": "Pattern simplification."},
        })
        mock_client = MockGeminiClient([valid_json])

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
        client = LLMClient(api_key="test-key", model="gemini-2.5-flash", temperature=0.0)
        self.assertEqual(client.model, "gemini-2.5-flash")
        self.assertEqual(client.temperature, 0.0)
        self.assertEqual(client.api_key, "test-key")

    # ---------------------------------------------------------
    # Test 10: Temperature propagation end-to-end
    # ---------------------------------------------------------
    def test_select_passes_propagates_custom_temperature(self):
        """select_passes with temperature=0.7 passes 0.7 into GenerateContentConfig."""
        valid_json = json.dumps({
            "sequence": ["P1"],
            "reasoning": {"P1": "Redundant pass removal."},
        })
        mock_client = MockGeminiClient([valid_json])

        result = select_passes(
            self.features,
            client=mock_client,
            temperature=0.7,
        )

        self.assertEqual(result["sequence"], ["P1"])
        self.assertEqual(mock_client.call_count, 1)
        self.assertEqual(mock_client.last_kwargs["config"].temperature, 0.7)

    def test_select_passes_defaults_temperature_to_zero(self):
        """select_passes without explicit temperature defaults to 0.0 in GenerateContentConfig."""
        valid_json = json.dumps({
            "sequence": ["P1"],
            "reasoning": {"P1": "Redundant pass removal."},
        })
        mock_client = MockGeminiClient([valid_json])

        result = select_passes(self.features, client=mock_client)

        self.assertEqual(result["sequence"], ["P1"])
        self.assertEqual(mock_client.call_count, 1)
        self.assertEqual(DEFAULT_TEMPERATURE, 0.0)
        self.assertEqual(mock_client.last_kwargs["config"].temperature, 0.0)

    # ---------------------------------------------------------
    # Gemini request shape: structured output config
    # ---------------------------------------------------------
    def test_request_uses_schema_constrained_json_output(self):
        """generate_content is called with model, prompt, system instruction, and a JSON response schema."""
        valid_json = json.dumps({
            "sequence": ["P3"],
            "reasoning": {"P3": "Consecutive rotations."},
        })
        mock_client = MockGeminiClient([valid_json])

        select_passes(self.features, client=mock_client)

        kwargs = mock_client.last_kwargs
        self.assertEqual(kwargs["model"], DEFAULT_MODEL)
        self.assertIsInstance(kwargs["contents"], str)
        self.assertIn("### INPUT: MEASURED CIRCUIT FEATURES", kwargs["contents"])
        config = kwargs["config"]
        self.assertIsInstance(config, types.GenerateContentConfig)
        self.assertEqual(config.system_instruction, SYSTEM_PROMPT)
        self.assertEqual(config.response_mime_type, "application/json")
        self.assertEqual(config.response_schema, build_response_schema())
        self.assertTrue(config.automatic_function_calling.disable)

    def test_response_schema_matches_output_contract(self):
        """Schema requires sequence + reasoning and restricts sequence items to PASS_CATALOGUE IDs."""
        schema = build_response_schema()
        pass_ids = list(PASS_CATALOGUE.keys())

        self.assertEqual(schema.type, types.Type.OBJECT)
        self.assertEqual(schema.required, ["sequence", "reasoning"])

        sequence = schema.properties["sequence"]
        self.assertEqual(sequence.type, types.Type.ARRAY)
        self.assertEqual(sequence.min_items, 1)
        self.assertEqual(sequence.items.type, types.Type.STRING)
        self.assertEqual(sequence.items.enum, pass_ids)

        reasoning = schema.properties["reasoning"]
        self.assertEqual(reasoning.type, types.Type.OBJECT)
        self.assertEqual(list(reasoning.properties.keys()), pass_ids)
        for prop in reasoning.properties.values():
            self.assertEqual(prop.type, types.Type.STRING)

    # ---------------------------------------------------------
    # Contract pinning: return shape and BASELINE_REASONING
    # (main.py and evaluation/ depend on these staying identical)
    # ---------------------------------------------------------
    def test_baseline_reasoning_content_unchanged(self):
        """BASELINE_REASONING is pinned to its exact pre-Gemini-migration text."""
        self.assertEqual(
            BASELINE_REASONING,
            {
                "P1": "Baseline fallback: Redundant Gate Removal",
                "P2": "Baseline fallback: Inverse Gate Cancellation",
                "P3": "Baseline fallback: Rotation Gate Merging",
                "P4": "Baseline fallback: Gate Pattern Simplification",
                "P5": "Baseline fallback: Circuit Depth Reduction",
                "P6": "Baseline fallback: Unnecessary Operation Removal",
            },
        )
        self.assertEqual(list(BASELINE_REASONING.keys()), BASELINE_SEQUENCE)

    def test_llm_return_shape_unchanged(self):
        """A successful call returns exactly the keys sequence/reasoning/source/attempts."""
        valid_json = json.dumps({
            "sequence": ["P2"],
            "reasoning": {"P2": "Inverse pairs detected."},
        })
        result = select_passes(self.features, client=MockGeminiClient([valid_json]))

        self.assertEqual(set(result.keys()), {"sequence", "reasoning", "source", "attempts"})
        self.assertIsInstance(result["sequence"], list)
        self.assertIsInstance(result["reasoning"], dict)
        self.assertEqual(result["source"], "llm")

    def test_fallback_return_shape_unchanged(self):
        """A fallback returns exactly the keys sequence/reasoning/source/fallback_reason."""
        result = select_passes(
            self.features,
            client=MockGeminiClient([RuntimeError("down"), RuntimeError("still down")]),
        )

        self.assertEqual(
            set(result.keys()), {"sequence", "reasoning", "source", "fallback_reason"}
        )
        self.assertEqual(result["sequence"], BASELINE_SEQUENCE)
        self.assertEqual(result["reasoning"], BASELINE_REASONING)
        self.assertEqual(result["source"], "baseline_fallback")


if __name__ == "__main__":
    unittest.main()
