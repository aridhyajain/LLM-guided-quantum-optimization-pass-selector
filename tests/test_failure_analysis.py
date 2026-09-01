"""Unit tests for Phase 3 failure analysis & independent validator benchmark."""

import json
import os
import tempfile
import unittest

from experiments.failure_analysis import (
    DEFAULT_KNOWN_INVALID_CORPUS,
    FailureCategory,
    analyze_transcript_records,
    check_semantic_reasoning,
    classify_structural_failure,
    generate_human_readable_report,
    run_failure_analysis,
    run_validator_test_corpus,
)


class TestFailureAnalysis(unittest.TestCase):
    """Test suite for Phase 3 failure categorization, independent validator capability, and semantic checks."""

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
    # 2. Independent Validator Capability Experiment Tests
    # ---------------------------------------------------------
    def test_run_validator_test_corpus_default(self):
        """Runs the real validator on the independent known-invalid corpus."""
        res = run_validator_test_corpus()

        self.assertEqual(res["known_invalid_cases"], 10)
        self.assertEqual(res["known_valid_control_cases"], 2)
        self.assertEqual(res["caught_cases"], 10)
        self.assertEqual(res["missed_cases"], 0)
        self.assertEqual(res["validator_catch_rate_known_invalid"], 1.0)
        self.assertEqual(len(res["miss_details"]), 0)

    def test_run_validator_test_corpus_with_synthetic_miss(self):
        """Synthetic fixture with a known-invalid case that validator accepts records a miss."""
        custom_corpus = [
            # 1 known invalid case (e.g. broken JSON) -> caught
            {
                "case_id": "c1",
                "expected_category": FailureCategory.INVALID_JSON,
                "is_known_invalid": True,
                "raw_response": "{broken",
            },
            # 1 known invalid case that syntactically looks valid to the validator -> missed
            {
                "case_id": "c2",
                "expected_category": "SEMANTIC_FAILURE_NOT_STRUCTURAL",
                "is_known_invalid": True,
                "raw_response": '{"sequence": ["P1"], "reasoning": {"P1": "Valid syntax"}}',
            },
        ]
        res = run_validator_test_corpus(custom_corpus)

        self.assertEqual(res["known_invalid_cases"], 2)
        self.assertEqual(res["caught_cases"], 1)
        self.assertEqual(res["missed_cases"], 1)
        self.assertEqual(res["validator_catch_rate_known_invalid"], 0.5)
        self.assertEqual(len(res["miss_details"]), 1)
        self.assertEqual(res["miss_details"][0]["case_id"], "c2")

    def test_run_validator_test_corpus_empty(self):
        """Empty corpus returns None catch rate."""
        res = run_validator_test_corpus([])

        self.assertEqual(res["known_invalid_cases"], 0)
        self.assertIsNone(res["validator_catch_rate_known_invalid"])

    # ---------------------------------------------------------
    # 3. 3-State Semantic Model Tests (True, False, None)
    # ---------------------------------------------------------
    def test_semantic_claim_three_state_model(self):
        """Verifies SUPPORTED -> True, SUSPICIOUS -> False, NOT_CHECKABLE -> None."""
        # Case 1: SUPPORTED -> claim_supported is True
        parsed_sup = {"sequence": ["P2"], "reasoning": {"P2": "The circuit contains adjacent inverse pairs."}}
        claims_sup = check_semantic_reasoning(parsed_sup, {"adjacent_inverse_pair_count": 2})
        self.assertEqual(claims_sup[0]["status"], "SUPPORTED")
        self.assertIs(claims_sup[0]["claim_supported"], True)

        # Case 2: SUSPICIOUS -> claim_supported is False
        parsed_sus = {"sequence": ["P2"], "reasoning": {"P2": "The circuit contains adjacent inverse pairs."}}
        claims_sus = check_semantic_reasoning(parsed_sus, {"adjacent_inverse_pair_count": 0})
        self.assertEqual(claims_sus[0]["status"], "SUSPICIOUS")
        self.assertIs(claims_sus[0]["claim_supported"], False)

        # Case 3: NOT_CHECKABLE (negation) -> claim_supported is None
        parsed_neg = {"sequence": ["P2"], "reasoning": {"P2": "There are no inverse pairs on wire 0."}}
        claims_neg = check_semantic_reasoning(parsed_neg, {"adjacent_inverse_pair_count": 0})
        self.assertEqual(claims_neg[0]["status"], "NOT_CHECKABLE")
        self.assertIsNone(claims_neg[0]["claim_supported"])

        # Case 4: NOT_CHECKABLE (vague quantity) -> claim_supported is None
        parsed_vague = {"sequence": ["P2"], "reasoning": {"P2": "The circuit contains many inverse pairs."}}
        claims_vague = check_semantic_reasoning(parsed_vague, {"adjacent_inverse_pair_count": 1})
        self.assertEqual(claims_vague[0]["status"], "NOT_CHECKABLE")
        self.assertIsNone(claims_vague[0]["claim_supported"])

    def test_semantic_negation_cnot_gates(self):
        """Reasoning stating 'The circuit contains no CNOT gates' -> NOT_CHECKABLE, claim_supported=None."""
        parsed = {
            "sequence": ["P1"],
            "reasoning": {"P1": "The circuit contains no CNOT gates, only single-qubit gates."},
        }
        features = {"two_qubit_gate_count": 0, "cnot_count": 0}
        claims = check_semantic_reasoning(parsed, features)

        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["status"], "NOT_CHECKABLE")
        self.assertIsNone(claims[0]["claim_supported"])

    def test_semantic_consecutive_rotations_contradiction(self):
        """Reasoning claims consecutive rotations when measured count is 0 -> SUSPICIOUS, claim_supported=False."""
        parsed = {
            "sequence": ["P3"],
            "reasoning": {"P3": "Circuit has consecutive rotation gates on wire 0."},
        }
        features = {"consecutive_rotation_count": 0}
        claims = check_semantic_reasoning(parsed, features)

        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["status"], "SUSPICIOUS")
        self.assertIs(claims[0]["claim_supported"], False)

    # ---------------------------------------------------------
    # 4. Request-Level Identification & Grouping Tests
    # ---------------------------------------------------------
    def test_request_grouping_with_explicit_request_id(self):
        """Multiple attempts sharing explicit request_id are grouped into 1 request."""
        records = [
            {
                "request_id": "req_100",
                "circuit_id": "c1",
                "attempt": 1,
                "raw_response": "broken",
                "parsed_output": None,
                "validation_status": "invalid",
                "retry_used": False,
            },
            {
                "request_id": "req_100",
                "circuit_id": "c1",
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

    def test_independent_requests_remain_separate(self):
        """Distinct request identifiers are counted as distinct requests."""
        records = [
            {
                "request_id": "req_001",
                "attempt": 1,
                "raw_response": '{"sequence": ["P1"], "reasoning": {"P1": "r1"}}',
                "parsed_output": {"sequence": ["P1"], "reasoning": {"P1": "r1"}},
                "validation_status": "valid",
            },
            {
                "request_id": "req_002",
                "attempt": 1,
                "raw_response": '{"sequence": ["P2"], "reasoning": {"P2": "r2"}}',
                "parsed_output": {"sequence": ["P2"], "reasoning": {"P2": "r2"}},
                "validation_status": "valid",
            },
        ]
        analysis = analyze_transcript_records(records)
        self.assertEqual(analysis["summary"]["total_requests"], 2)

    # ---------------------------------------------------------
    # 5. API Exception Exclusion & Malformed JSONL Handling
    # ---------------------------------------------------------
    def test_api_exception_excluded_from_catch_rate(self):
        """API exceptions do not enter validator catch rate calculation."""
        records = [
            {
                "circuit_id": "api_0",
                "attempt": 1,
                "raw_response": None,
                "parsed_output": None,
                "validation_status": "invalid",
                "error_message": "Server unreachable",
            },
            {
                "circuit_id": "struct_0",
                "attempt": 1,
                "raw_response": '{"sequence": ["P99"]}',
                "parsed_output": None,
                "validation_status": "invalid",
            },
        ]
        analysis = analyze_transcript_records(records)
        summary = analysis["summary"]

        self.assertEqual(summary["api_exception_count"], 1)
        self.assertEqual(summary["structurally_invalid_attempts"], 1)
        self.assertEqual(summary["validator_caught_attempts"], 1)
        self.assertEqual(summary["validator_rejection_rate_on_observed_structural_failures"], 1.0)

    def test_malformed_jsonl_record_counting(self):
        """Malformed JSONL lines are counted in malformed_records_skipped."""
        log_file = os.path.join(self.temp_dir.name, "malformed_test.jsonl")
        with open(log_file, "w", encoding="utf-8") as f:
            f.write('{"circuit_id": "c1", "raw_response": "{\\"sequence\\": [\\"P1\\"], \\"reasoning\\": {\\"P1\\": \\"r1\\"}}", "parsed_output": {"sequence": ["P1"], "reasoning": {"P1": "r1"}}, "validation_status": "valid"}\n')
            f.write('BROKEN LINE\n')
            f.write('{"circuit_id": "c2", "raw_response": "{\\"sequence\\": [\\"P2\\"], \\"reasoning\\": {\\"P2\\": \\"r2\\"}}", "parsed_output": {"sequence": ["P2"], "reasoning": {"P2": "r2"}}, "validation_status": "valid"}\n')

        analysis = run_failure_analysis(
            transcript_path=log_file,
            save_results=False,
        )

        meta = analysis["metadata"]
        self.assertEqual(meta["total_records_analyzed"], 2)
        self.assertEqual(meta["malformed_records_skipped"], 1)

    def test_analysis_is_deterministic_and_reproducible(self):
        """Running analysis twice produces identical statistics."""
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
