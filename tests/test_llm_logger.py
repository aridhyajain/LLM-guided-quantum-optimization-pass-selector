"""Unit tests for structured LLM interaction logger (llm/logger.py)."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from llm.logger import LLMLogger, log_llm_interaction


class TestLLMLogger(unittest.TestCase):
    """Test suite for LLMLogger and JSONL transcript recording."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log_path = os.path.join(self.temp_dir.name, "test_transcripts.jsonl")
        self.logger = LLMLogger(log_path=self.log_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_log_valid_interaction(self):
        """Valid interaction is written as a valid single-line JSON record."""
        prompt = "Test prompt for circuit"
        raw_response = '{"sequence": ["P2"], "reasoning": {"P2": "reason"}}'
        parsed_output = {"sequence": ["P2"], "reasoning": {"P2": "reason"}}

        success = self.logger.log(
            model="gpt-4o-mini",
            prompt=prompt,
            raw_response=raw_response,
            parsed_output=parsed_output,
            validation_status="valid",
            circuit_id="circuit_01",
        )

        self.assertTrue(success)
        self.assertTrue(os.path.exists(self.log_path))

        with open(self.log_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        self.assertEqual(len(lines), 1)
        record = json.loads(lines[0])
        self.assertEqual(record["model"], "gpt-4o-mini")
        self.assertEqual(record["circuit_id"], "circuit_01")
        self.assertEqual(record["validation_status"], "valid")
        self.assertEqual(record["parsed_output"]["sequence"], ["P2"])
        self.assertFalse(record["retry_used"])
        self.assertFalse(record["fallback_used"])
        self.assertIn("timestamp", record)

    def test_log_multiple_records_append_behavior(self):
        """Multiple interactions append sequentially to the transcript log."""
        self.logger.log(
            model="gpt-4o-mini",
            prompt="Prompt 1",
            raw_response="invalid response",
            parsed_output=None,
            validation_status="invalid",
            attempt=1,
            retry_used=False,
            error_message="JSONDecodeError",
        )
        self.logger.log(
            model="gpt-4o-mini",
            prompt="Prompt 2",
            raw_response='{"sequence": ["P1"], "reasoning": {"P1": "r1"}}',
            parsed_output={"sequence": ["P1"], "reasoning": {"P1": "r1"}},
            validation_status="valid",
            attempt=2,
            retry_used=True,
        )

        with open(self.log_path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["validation_status"], "invalid")
        self.assertEqual(records[0]["attempt"], 1)
        self.assertFalse(records[0]["retry_used"])

        self.assertEqual(records[1]["validation_status"], "valid")
        self.assertEqual(records[1]["attempt"], 2)
        self.assertTrue(records[1]["retry_used"])

    def test_log_fallback_event(self):
        """Fallback event records fallback_used=True and fallback payload."""
        self.logger.log(
            model="gpt-4o-mini",
            prompt="Prompt",
            raw_response=None,
            parsed_output={"sequence": ["P1", "P2", "P3", "P4", "P5", "P6"]},
            validation_status="fallback",
            attempt=2,
            retry_used=True,
            fallback_used=True,
            error_message="Timeout on attempt 2",
        )

        with open(self.log_path, "r", encoding="utf-8") as f:
            record = json.loads(f.readline())

        self.assertTrue(record["fallback_used"])
        self.assertEqual(record["validation_status"], "fallback")
        self.assertIn("Timeout", record["error_message"])

    def test_logging_failure_is_non_fatal(self):
        """Filesystem or write errors return False and do not raise unhandled exceptions."""
        with patch("builtins.open", side_effect=PermissionError("Mock write denied")):
            success = self.logger.log(
                model="gpt-4o-mini",
                prompt="Prompt",
                raw_response="response",
                parsed_output={"sequence": ["P2"]},
                validation_status="valid",
            )
            self.assertFalse(success)

    def test_convenience_log_function(self):
        """log_llm_interaction functional wrapper correctly appends to target log path."""
        success = log_llm_interaction(
            model="gpt-4o-mini",
            prompt="Test",
            raw_response="raw",
            parsed_output={"sequence": ["P3"], "reasoning": {"P3": "r"}},
            validation_status="valid",
            log_path=self.log_path,
        )
        self.assertTrue(success)

        with open(self.log_path, "r", encoding="utf-8") as f:
            record = json.loads(f.readline())
        self.assertEqual(record["parsed_output"]["sequence"], ["P3"])


if __name__ == "__main__":
    unittest.main()
