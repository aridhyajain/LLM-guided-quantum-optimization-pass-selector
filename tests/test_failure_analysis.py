"""Unit tests for Phase 3 failure mode analysis (experiments/failure_analysis.py)."""

import json
import os
import tempfile
import unittest

from experiments.failure_analysis import (
    FailureCategory,
    analyze_transcript_records,
    check_semantic_reasoning,
    classify_structural_failure,
    generate_human_readable_report,
    run_failure_analysis,
)


class TestFailureAnalysis(unittest.TestCase):
    """Test suite for Phase 3 failure categorization, catch rate, and semantic checks."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    # ---------------------------------------------------------
    # 1. Structural Failure Taxonomy Tests
    # ---------------------------------------------------------
    def test_classify_valid_response(self):
        raw = '{"sequence": ["P2", "P3"], "reasoning": {"P2": "r2", "P3": "r3"}}'
        parsed = {"sequence": ["P2", "P3"], "reasoning": {"P2": "r2", "P3": "r3"}}
        cat, msg = classify_structural_failure(raw, parsed)
        self.assertIsNone(cat)
        self.assertIsNone(msg)

    def test_classify_invalid_json(self):
        raw = '{"sequence": ["P1", broken json...'
        cat, msg = classify_structural_failure(raw, None)
        self.assertEqual(cat, FailureCategory.INVALID_JSON)

    def test_classify_invalid_top_level_structure(self):
        raw = '["P1", "P2"]'
        cat, msg = classify_structural_failure(raw, None)
        self.assertEqual(cat, FailureCategory.INVALID_TOP_LEVEL_STRUCTURE)

    def test_classify_missing_required_keys(self):
        raw = '{"sequence": ["P1"]}'
        cat, msg = classify_structural_failure(raw, None)
        self.assertEqual(cat, FailureCategory.MISSING_REQUIRED_KEYS)

    def test_classify_invalid_sequence_type(self):
        raw = '{"sequence": "P1, P2", "reasoning": {"P1": "r1"}}'
        cat, msg = classify_structural_failure(raw, None)
        self.assertEqual(cat, FailureCategory.INVALID_SEQUENCE_TYPE)

    def test_classify_empty_sequence(self):
        raw = '{"sequence": [], "reasoning": {}}'
        cat, msg = classify_structural_failure(raw, None)
        self.assertEqual(cat, FailureCategory.EMPTY_SEQUENCE)

    def test_classify_unknown_pass_id(self):
        raw = '{"sequence": ["P99"], "reasoning": {"P99": "unknown"}}'
        cat, msg = classify_structural_failure(raw, None)
        self.assertEqual(cat, FailureCategory.UNKNOWN_PASS_ID)

    def test_classify_duplicate_pass(self):
        raw = '{"sequence": ["P1", "P1"], "reasoning": {"P1": "r1"}}'
        cat, msg = classify_structural_failure(raw, None)
        self.assertEqual(cat, FailureCategory.DUPLICATE_PASS)

    def test_classify_missing_reasoning(self):
        raw = '{"sequence": ["P1", "P2"], "reasoning": {"P1": "r1"}}'
        cat, msg = classify_structural_failure(raw, None)
        self.assertEqual(cat, FailureCategory.MISSING_REASONING)

    def test_classify_extra_reasoning_key(self):
        raw = '{"sequence": ["P1"], "reasoning": {"P1": "r1", "P2": "r2"}}'
        cat, msg = classify_structural_failure(raw, None)
        self.assertEqual(cat, FailureCategory.EXTRA_REASONING_KEY)

    def test_classify_invalid_reasoning_value(self):
        raw = '{"sequence": ["P1"], "reasoning": {"P1": 123}}'
        cat, msg = classify_structural_failure(raw, None)
        self.assertEqual(cat, FailureCategory.INVALID_REASONING_VALUE)

    def test_classify_api_exception(self):
        cat, msg = classify_structural_failure(None, None, error_message="API timeout")
        self.assertEqual(cat, FailureCategory.API_EXCEPTION)

    # ---------------------------------------------------------
    # 2. Semantic Feature-Grounded Checks & Negation Handling
    # ---------------------------------------------------------
    def test_semantic_check_inverse_contradiction_is_suspicious(self):
        """Reasoning claims inverse pairs exist when measured count is 0 -> SUSPICIOUS."""
        parsed = {
            "sequence": ["P2"],
            "reasoning": {"P2": "The circuit contains adjacent inverse pairs."},
        }
        features = {"adjacent_inverse_pair_count": 0}
        claims = check_semantic_reasoning(parsed, features)

        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["status"], "SUSPICIOUS")
        self.assertFalse(claims[0]["claim_supported"])

    def test_semantic_check_inverse_supported(self):
        """Reasoning claims inverse pairs when measured count > 0 -> SUPPORTED."""
        parsed = {
            "sequence": ["P2"],
            "reasoning": {"P2": "The circuit contains adjacent inverse pairs."},
        }
        features = {"adjacent_inverse_pair_count": 2}
        claims = check_semantic_reasoning(parsed, features)

        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["status"], "SUPPORTED")
        self.assertTrue(claims[0]["claim_supported"])

    def test_semantic_negation_inverse_pairs(self):
        """Reasoning stating 'There are no inverse pairs' -> NOT_CHECKABLE (not positive assertion)."""
        parsed = {
            "sequence": ["P2"],
            "reasoning": {"P2": "There are no inverse pairs present on wire 0."},
        }
        features = {"adjacent_inverse_pair_count": 0}
        claims = check_semantic_reasoning(parsed, features)

        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["status"], "NOT_CHECKABLE")

    def test_semantic_negation_cnot_gates(self):
        """Reasoning stating 'The circuit contains no CNOT gates' -> NOT_CHECKABLE."""
        parsed = {
            "sequence": ["P1"],
            "reasoning": {"P1": "The circuit contains no CNOT gates, only single-qubit gates."},
        }
        features = {"two_qubit_gate_count": 0, "cnot_count": 0}
        claims = check_semantic_reasoning(parsed, features)

        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["status"], "NOT_CHECKABLE")

    def test_semantic_vague_quantity_claims(self):
        """Reasoning with vague quantifiers ('many inverse pairs') -> NOT_CHECKABLE."""
        parsed = {
            "sequence": ["P2"],
            "reasoning": {"P2": "The circuit contains many inverse pairs that cancel out."},
        }
        features = {"adjacent_inverse_pair_count": 1}
        claims = check_semantic_reasoning(parsed, features)

        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["status"], "NOT_CHECKABLE")

    def test_semantic_check_general_unasserted_reason_is_not_checkable(self):
        """General reasoning without specific structural assertion -> NOT_CHECKABLE."""
        parsed = {
            "sequence": ["P2"],
            "reasoning": {"P2": "P2 is a standard cleanup pass for circuit simplification."},
        }
        features = {"adjacent_inverse_pair_count": 0}
        claims = check_semantic_reasoning(parsed, features)

        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["status"], "NOT_CHECKABLE")

    def test_semantic_check_consecutive_rotations_contradiction(self):
        """Reasoning claims consecutive rotations when measured count is 0 -> SUSPICIOUS."""
        parsed = {
            "sequence": ["P3"],
            "reasoning": {"P3": "Circuit has consecutive rotation gates on wire 0."},
        }
        features = {"consecutive_rotation_count": 0}
        claims = check_semantic_reasoning(parsed, features)

        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["status"], "SUSPICIOUS")

    # ---------------------------------------------------------
    # 3. Catch Rate & Aggregation Tests
    # ---------------------------------------------------------
    def test_api_exception_excluded_from_validator_catch_rate(self):
        """5 API exceptions + 4 structural failures -> structural failures=4, catch rate=100%, not 9."""
        records = []
        # 5 API exceptions
        for i in range(5):
            records.append({
                "circuit_id": f"api_err_{i}",
                "attempt": 1,
                "raw_response": None,
                "parsed_output": None,
                "validation_status": "invalid",
                "error_message": "Server unreachable",
            })
        # 4 structural failures (caught by validator)
        for i in range(4):
            records.append({
                "circuit_id": f"struct_err_{i}",
                "attempt": 1,
                "raw_response": '{"sequence": ["P99"]}',
                "parsed_output": None,
                "validation_status": "invalid",
            })

        analysis = analyze_transcript_records(records)
        summary = analysis["summary"]

        self.assertEqual(summary["total_attempts"], 9)
        self.assertEqual(summary["api_exception_count"], 5)
        self.assertEqual(summary["structurally_invalid_attempts"], 4)
        self.assertEqual(summary["validator_caught_attempts"], 4)
        self.assertEqual(summary["validator_misses"], 0)
        self.assertEqual(summary["validator_catch_rate"], 1.0)
        self.assertEqual(summary["api_exception_rate"], round(5 / 9, 4))

    def test_empty_structural_failures_yields_none_catch_rate(self):
        """0 structural failures yields validator_catch_rate=None and report contains 'N/A'."""
        records = [
            {
                "circuit_id": "c1",
                "attempt": 1,
                "raw_response": '{"sequence": ["P1"], "reasoning": {"P1": "r1"}}',
                "parsed_output": {"sequence": ["P1"], "reasoning": {"P1": "r1"}},
                "validation_status": "valid",
            }
        ]

        analysis = analyze_transcript_records(records)
        summary = analysis["summary"]

        self.assertEqual(summary["structurally_invalid_attempts"], 0)
        self.assertIsNone(summary["validator_catch_rate"])

        report = generate_human_readable_report(analysis)
        self.assertIn("Validator Catch Rate              : N/A", report)

    def test_mixed_failure_categories(self):
        """Distinct failure types are tracked accurately across categories."""
        records = [
            {
                "circuit_id": "c1",
                "attempt": 1,
                "raw_response": None,
                "parsed_output": None,
                "validation_status": "invalid",
                "error_message": "Network timeout",
            },
            {
                "circuit_id": "c2",
                "attempt": 1,
                "raw_response": "not json",
                "parsed_output": None,
                "validation_status": "invalid",
            },
            {
                "circuit_id": "c3",
                "attempt": 1,
                "raw_response": '{"sequence": ["P99"], "reasoning": {"P99": "r"}}',
                "parsed_output": None,
                "validation_status": "invalid",
            },
            {
                "circuit_id": "c4",
                "attempt": 1,
                "raw_response": '{"sequence": [], "reasoning": {}}',
                "parsed_output": None,
                "validation_status": "invalid",
            },
        ]

        analysis = analyze_transcript_records(records)
        failures = analysis["failure_counts"]

        self.assertEqual(failures[FailureCategory.API_EXCEPTION], 1)
        self.assertEqual(failures[FailureCategory.INVALID_JSON], 1)
        self.assertEqual(failures[FailureCategory.UNKNOWN_PASS_ID], 1)
        self.assertEqual(failures[FailureCategory.EMPTY_SEQUENCE], 1)
        self.assertEqual(analysis["summary"]["structurally_invalid_attempts"], 3)
        self.assertEqual(analysis["summary"]["api_exception_count"], 1)

    # ---------------------------------------------------------
    # 4. Request-Level Retry & Fallback Tests
    # ---------------------------------------------------------
    def test_retry_recovery_request_analysis(self):
        """Request with invalid attempt 1 and valid attempt 2 records successful retry recovery."""
        records = [
            {
                "circuit_id": "circ_01",
                "attempt": 1,
                "raw_response": "broken",
                "parsed_output": None,
                "validation_status": "invalid",
                "retry_used": False,
            },
            {
                "circuit_id": "circ_01",
                "attempt": 2,
                "raw_response": '{"sequence": ["P1"], "reasoning": {"P1": "r1"}}',
                "parsed_output": {"sequence": ["P1"], "reasoning": {"P1": "r1"}},
                "validation_status": "valid",
                "retry_used": True,
            },
        ]

        analysis = analyze_transcript_records(records)
        summary = analysis["summary"]

        self.assertEqual(summary["total_requests"], 1)
        self.assertEqual(summary["total_attempts"], 2)
        self.assertEqual(summary["retry_triggering_requests"], 1)
        self.assertEqual(summary["retry_recovered_requests"], 1)
        self.assertEqual(summary["retry_recovery_rate"], 1.0)
        self.assertEqual(summary["unrecovered_fallback_requests"], 0)

    def test_unrecovered_fallback_request_analysis(self):
        """Request with fallback records unrecovered fallback request."""
        records = [
            {
                "circuit_id": "circ_02",
                "attempt": 1,
                "raw_response": "broken",
                "parsed_output": None,
                "validation_status": "invalid",
                "retry_used": False,
            },
            {
                "circuit_id": "circ_02",
                "attempt": 2,
                "raw_response": "broken again",
                "parsed_output": None,
                "validation_status": "fallback",
                "retry_used": True,
                "fallback_used": True,
            },
        ]

        analysis = analyze_transcript_records(records)
        summary = analysis["summary"]

        self.assertEqual(summary["total_requests"], 1)
        self.assertEqual(summary["retry_triggering_requests"], 1)
        self.assertEqual(summary["retry_recovered_requests"], 0)
        self.assertEqual(summary["retry_recovery_rate"], 0.0)
        self.assertEqual(summary["unrecovered_fallback_requests"], 1)
        self.assertEqual(summary["fallback_rate"], 1.0)

    # ---------------------------------------------------------
    # 5. Edge Cases & Robustness
    # ---------------------------------------------------------
    def test_empty_transcript_handling(self):
        """Missing or empty transcript file returns clean empty summary with None catch rate."""
        analysis = analyze_transcript_records([])
        self.assertEqual(analysis["summary"]["total_attempts"], 0)
        self.assertIsNone(analysis["summary"]["validator_catch_rate"])

    def test_malformed_jsonl_record_counting(self):
        """Malformed JSONL lines are counted in malformed_records_skipped and valid records processed."""
        log_file = os.path.join(self.temp_dir.name, "malformed_test.jsonl")
        with open(log_file, "w", encoding="utf-8") as f:
            f.write('{"circuit_id": "c1", "raw_response": "{\\"sequence\\": [\\"P1\\"], \\"reasoning\\": {\\"P1\\": \\"r1\\"}}", "parsed_output": {"sequence": ["P1"], "reasoning": {"P1": "r1"}}, "validation_status": "valid"}\n')
            f.write('NOT VALID JSON LINE AT ALL\n')
            f.write('{"circuit_id": "c2", "raw_response": "{\\"sequence\\": [\\"P2\\"], \\"reasoning\\": {\\"P2\\": \\"r2\\"}}", "parsed_output": {"sequence": ["P2"], "reasoning": {"P2": "r2"}}, "validation_status": "valid"}\n')

        analysis = run_failure_analysis(
            transcript_path=log_file,
            save_results=False,
        )

        self.assertEqual(analysis["metadata"]["total_records_analyzed"], 2)
        self.assertEqual(analysis["metadata"]["malformed_records_skipped"], 1)
        self.assertEqual(analysis["summary"]["total_attempts"], 2)

    def test_analysis_is_deterministic_and_reproducible(self):
        """Running analysis twice on identical input produces identical statistics."""
        records = [
            {
                "circuit_id": "c1",
                "attempt": 1,
                "raw_response": '{"sequence": ["P2"], "reasoning": {"P2": "r2"}}',
                "parsed_output": {"sequence": ["P2"], "reasoning": {"P2": "r2"}},
                "validation_status": "valid",
            }
        ]
        res1 = analyze_transcript_records(records)
        res2 = analyze_transcript_records(records)

        self.assertEqual(res1["summary"], res2["summary"])
        self.assertEqual(res1["failure_counts"], res2["failure_counts"])
        self.assertEqual(res1["semantic_analysis"], res2["semantic_analysis"])


if __name__ == "__main__":
    unittest.main()
