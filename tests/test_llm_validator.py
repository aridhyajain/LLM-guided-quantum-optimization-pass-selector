"""Unit tests for LLM response validation (llm/validator.py)."""

import unittest
from llm.prompt import PASS_CATALOGUE
from llm.validator import (
    VALID_PASSES,
    extract_json_text,
    parse_and_validate,
    validate_response,
    validate_sequence,
)


class TestLLMValidator(unittest.TestCase):
    """Test suite for output validator and defensive JSON parser."""

    # ---------------------------------------------------------
    # Test 1: Valid response
    # ---------------------------------------------------------
    def test_valid_response(self):
        """Test 1: Valid response with sequence and reasoning is accepted."""
        payload = {
            "sequence": ["P2", "P3"],
            "reasoning": {
                "P2": "Inverse pairs are present.",
                "P3": "Consecutive rotations are present.",
            },
        }
        is_valid, msg = validate_response(payload)
        self.assertTrue(is_valid, f"Expected valid response, got error: {msg}")

        # Also test with all valid passes
        full_payload = {
            "sequence": ["P1", "P2", "P3", "P4", "P5", "P6"],
            "reasoning": {
                "P1": "Redundant gates present",
                "P2": "Inverse pairs present",
                "P3": "Rotations can merge",
                "P4": "Patterns found",
                "P5": "Depth reducible",
                "P6": "Unnecessary ops present",
            },
        }
        is_valid, msg = validate_response(full_payload)
        self.assertTrue(is_valid)

    # ---------------------------------------------------------
    # Test 2: Unknown pass
    # ---------------------------------------------------------
    def test_unknown_pass_rejected(self):
        """Test 2: Unknown pass ID (e.g. P99) is rejected."""
        payload = {
            "sequence": ["P2", "P99"],
            "reasoning": {
                "P2": "Reason",
                "P99": "Reason",
            },
        }
        is_valid, msg = validate_response(payload)
        self.assertFalse(is_valid)
        self.assertIn("Unknown pass", msg)

    # ---------------------------------------------------------
    # Test 3: Empty sequence
    # ---------------------------------------------------------
    def test_empty_sequence_rejected(self):
        """Test 3: Empty sequence is rejected."""
        payload = {
            "sequence": [],
            "reasoning": {},
        }
        is_valid, msg = validate_response(payload)
        self.assertFalse(is_valid)
        self.assertIn("non-empty list", msg)

    # ---------------------------------------------------------
    # Test 4: Missing reasoning
    # ---------------------------------------------------------
    def test_missing_reasoning_rejected(self):
        """Test 4: Missing reasoning entry for a selected pass is rejected."""
        payload = {
            "sequence": ["P2", "P3"],
            "reasoning": {
                "P2": "Reason for P2 only",
            },
        }
        is_valid, msg = validate_response(payload)
        self.assertFalse(is_valid)
        self.assertIn("Missing reasoning entry for selected pass 'P3'", msg)

    # ---------------------------------------------------------
    # Test 5: Wrong sequence type
    # ---------------------------------------------------------
    def test_wrong_sequence_type_rejected(self):
        """Test 5: Sequence of type string, int, or dict is rejected."""
        for invalid_seq in ["P2", 123, {"P2": True}, None]:
            payload = {
                "sequence": invalid_seq,
                "reasoning": {"P2": "Reason"},
            }
            is_valid, msg = validate_response(payload)
            self.assertFalse(is_valid, f"Expected rejection for sequence: {invalid_seq}")
            self.assertIn("Sequence must be a list", msg)

    # ---------------------------------------------------------
    # Test 6: Wrong reasoning type
    # ---------------------------------------------------------
    def test_wrong_reasoning_type_rejected(self):
        """Test 6: Reasoning value that is not a string (e.g., int, None) is rejected."""
        payload = {
            "sequence": ["P2"],
            "reasoning": {
                "P2": 123,
            },
        }
        is_valid, msg = validate_response(payload)
        self.assertFalse(is_valid)
        self.assertIn("must be a string", msg)

        # Reasoning field itself as non-dict
        payload_non_dict = {
            "sequence": ["P2"],
            "reasoning": "This is a string not a dict",
        }
        is_valid, msg = validate_response(payload_non_dict)
        self.assertFalse(is_valid)
        self.assertIn("'reasoning' field must be an object/dict", msg)

    # ---------------------------------------------------------
    # Test 7: Extra reasoning key (Fix #1)
    # ---------------------------------------------------------
    def test_extra_reasoning_key_rejected(self):
        """Test 7: Extra reasoning keys for unselected passes are rejected."""
        payload = {
            "sequence": ["P2"],
            "reasoning": {
                "P2": "Inverse pairs are present.",
                "P3": "Extra explanation for unselected pass P3.",
            },
        }
        is_valid, msg = validate_response(payload)
        self.assertFalse(is_valid)
        self.assertIn("Extra reasoning entry for unselected pass(es)", msg)
        self.assertIn("Reasoning keys must exactly match", msg)

        # Multiple extra keys
        payload_multiple_extra = {
            "sequence": ["P1"],
            "reasoning": {
                "P1": "Redundant gates.",
                "P2": "Extra 1.",
                "P3": "Extra 2.",
            },
        }
        is_valid, msg = validate_response(payload_multiple_extra)
        self.assertFalse(is_valid)
        self.assertIn("Extra reasoning entry", msg)

    # ---------------------------------------------------------
    # Test 8: Duplicate passes in sequence
    # ---------------------------------------------------------
    def test_duplicate_passes_rejected(self):
        """Duplicate passes in sequence (e.g. ['P1', 'P1']) are rejected."""
        payload = {
            "sequence": ["P1", "P1"],
            "reasoning": {
                "P1": "Reason",
            },
        }
        is_valid, msg = validate_response(payload)
        self.assertFalse(is_valid)
        self.assertIn("Duplicate pass(es)", msg)

    # ---------------------------------------------------------
    # Test 9: Non-dict top-level structures
    # ---------------------------------------------------------
    def test_non_dict_top_level_rejected(self):
        """Non-dict top-level outputs (None, str, list, int) are rejected."""
        for invalid_top in [None, "string", ["P1", "P2"], 42]:
            is_valid, msg = validate_response(invalid_top)
            self.assertFalse(is_valid)

    # ---------------------------------------------------------
    # Test 10: Empty top-level dict
    # ---------------------------------------------------------
    def test_empty_top_level_dict_rejected(self):
        """Empty top-level dict {} is rejected."""
        is_valid, msg = validate_response({})
        self.assertFalse(is_valid)
        self.assertIn("empty", msg)

    # ---------------------------------------------------------
    # Test 11: Empty or whitespace reasoning
    # ---------------------------------------------------------
    def test_empty_reasoning_string_rejected(self):
        """Empty string or whitespace-only reasoning is rejected."""
        payload = {
            "sequence": ["P2"],
            "reasoning": {"P2": "   "},
        }
        is_valid, msg = validate_response(payload)
        self.assertFalse(is_valid)
        self.assertIn("must not be empty", msg)

    # ---------------------------------------------------------
    # Test 12: Markdown JSON code block parsing
    # ---------------------------------------------------------
    def test_markdown_wrapped_json_parsed_and_validated(self):
        """JSON wrapped in markdown ```json ... ``` is parsed and validated cleanly."""
        raw_markdown = """```json
{
  "sequence": ["P2"],
  "reasoning": {
    "P2": "Inverse cancellation is appropriate."
  }
}
```"""
        is_valid, parsed, msg = parse_and_validate(raw_markdown)
        self.assertTrue(is_valid)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["sequence"], ["P2"])

    # ---------------------------------------------------------
    # Test 13: Malformed JSON string
    # ---------------------------------------------------------
    def test_malformed_json_string_rejected(self):
        """Raw non-JSON string is safely rejected without crashing."""
        raw_text = "This is not JSON at all."
        is_valid, parsed, msg = parse_and_validate(raw_text)
        self.assertFalse(is_valid)
        self.assertIsNone(parsed)
        self.assertIn("Malformed JSON", msg)

    # ---------------------------------------------------------
    # Test 14: Non-string element inside sequence list
    # ---------------------------------------------------------
    def test_sequence_elements_must_be_strings(self):
        """List with non-string elements is rejected."""
        payload = {
            "sequence": ["P1", 2, "P3"],
            "reasoning": {"P1": "r1", "2": "r2", "P3": "r3"},
        }
        is_valid, msg = validate_response(payload)
        self.assertFalse(is_valid)
        self.assertIn("Sequence elements must be strings", msg)

    # ---------------------------------------------------------
    # Test 15: VALID_PASSES consistency
    # ---------------------------------------------------------
    def test_valid_passes_matches_pass_catalogue(self):
        """VALID_PASSES matches PASS_CATALOGUE keys exactly."""
        self.assertEqual(VALID_PASSES, set(PASS_CATALOGUE.keys()))
        self.assertEqual(VALID_PASSES, {"P1", "P2", "P3", "P4", "P5", "P6"})


if __name__ == "__main__":
    unittest.main()
