"""Phase 3 M2: Explanation Quality, Failure Analysis, and Validator Benchmark.

Provides two distinct analysis flows:
1. Empirical Phase 2 Transcript Analysis: Evaluates observed LLM behavior,
   separates API transport failures from structural response errors, tracks retry/fallback,
   and checks deterministic feature-grounded reasoning claims.
2. Independent Validator Capability Experiment: Benchmarks the real validator
   (llm.validator.parse_and_validate) against an independent known-invalid test corpus
   to measure validator_catch_rate_known_invalid across all structural defect categories.
"""

from collections import defaultdict
from datetime import datetime, timezone
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from llm.validator import VALID_PASSES, extract_json_text, parse_and_validate

logger = logging.getLogger(__name__)

DEFAULT_TRANSCRIPT_PATH = os.path.join("results", "llm_transcripts.jsonl")


class FailureCategory:
    """Taxonomy of LLM failure categories with deterministic precedence."""

    API_EXCEPTION = "API_EXCEPTION"
    INVALID_JSON = "INVALID_JSON"
    INVALID_TOP_LEVEL_STRUCTURE = "INVALID_TOP_LEVEL_STRUCTURE"
    MISSING_REQUIRED_KEYS = "MISSING_REQUIRED_KEYS"
    INVALID_SEQUENCE_TYPE = "INVALID_SEQUENCE_TYPE"
    EMPTY_SEQUENCE = "EMPTY_SEQUENCE"
    UNKNOWN_PASS_ID = "UNKNOWN_PASS_ID"
    DUPLICATE_PASS = "DUPLICATE_PASS"
    MISSING_REASONING = "MISSING_REASONING"
    EXTRA_REASONING_KEY = "EXTRA_REASONING_KEY"
    INVALID_REASONING_VALUE = "INVALID_REASONING_VALUE"
    SEMANTICALLY_SUSPICIOUS_REASONING = "SEMANTICALLY_SUSPICIOUS_REASONING"
    VALID = "VALID"

    ALL_STRUCTURAL = [
        INVALID_JSON,
        INVALID_TOP_LEVEL_STRUCTURE,
        MISSING_REQUIRED_KEYS,
        INVALID_SEQUENCE_TYPE,
        EMPTY_SEQUENCE,
        UNKNOWN_PASS_ID,
        DUPLICATE_PASS,
        MISSING_REASONING,
        EXTRA_REASONING_KEY,
        INVALID_REASONING_VALUE,
    ]


# --------------------------------------------------------------------------
# Independent Known-Invalid Validator Test Corpus
# --------------------------------------------------------------------------
DEFAULT_KNOWN_INVALID_CORPUS: List[Dict[str, Any]] = [
    {
        "case_id": "corpus_inv_json_01",
        "expected_category": FailureCategory.INVALID_JSON,
        "is_known_invalid": True,
        "description": "Malformed JSON syntax with unclosed bracket",
        "raw_response": '{"sequence": ["P1", broken json syntax...',
    },
    {
        "case_id": "corpus_inv_top_01",
        "expected_category": FailureCategory.INVALID_TOP_LEVEL_STRUCTURE,
        "is_known_invalid": True,
        "description": "Top-level JSON is a list instead of object",
        "raw_response": '["P1", "P2"]',
    },
    {
        "case_id": "corpus_missing_keys_01",
        "expected_category": FailureCategory.MISSING_REQUIRED_KEYS,
        "is_known_invalid": True,
        "description": "Missing required reasoning key at top level",
        "raw_response": '{"sequence": ["P1"]}',
    },
    {
        "case_id": "corpus_inv_seq_type_01",
        "expected_category": FailureCategory.INVALID_SEQUENCE_TYPE,
        "is_known_invalid": True,
        "description": "Sequence is a comma-separated string rather than a list",
        "raw_response": '{"sequence": "P1, P2", "reasoning": {"P1": "r1"}}',
    },
    {
        "case_id": "corpus_empty_seq_01",
        "expected_category": FailureCategory.EMPTY_SEQUENCE,
        "is_known_invalid": True,
        "description": "Sequence list is empty",
        "raw_response": '{"sequence": [], "reasoning": {}}',
    },
    {
        "case_id": "corpus_unknown_pass_01",
        "expected_category": FailureCategory.UNKNOWN_PASS_ID,
        "is_known_invalid": True,
        "description": "Sequence contains unknown pass ID outside catalogue",
        "raw_response": '{"sequence": ["P99"], "reasoning": {"P99": "unknown pass"}}',
    },
    {
        "case_id": "corpus_dup_pass_01",
        "expected_category": FailureCategory.DUPLICATE_PASS,
        "is_known_invalid": True,
        "description": "Sequence contains duplicate pass IDs",
        "raw_response": '{"sequence": ["P1", "P1"], "reasoning": {"P1": "duplicate"}}',
    },
    {
        "case_id": "corpus_missing_reason_01",
        "expected_category": FailureCategory.MISSING_REASONING,
        "is_known_invalid": True,
        "description": "Reasoning dict is missing entry for selected pass P2",
        "raw_response": '{"sequence": ["P1", "P2"], "reasoning": {"P1": "reason 1"}}',
    },
    {
        "case_id": "corpus_extra_reason_01",
        "expected_category": FailureCategory.EXTRA_REASONING_KEY,
        "is_known_invalid": True,
        "description": "Reasoning dict contains unselected pass key P2",
        "raw_response": '{"sequence": ["P1"], "reasoning": {"P1": "reason 1", "P2": "extra reason"}}',
    },
    {
        "case_id": "corpus_inv_reason_val_01",
        "expected_category": FailureCategory.INVALID_REASONING_VALUE,
        "is_known_invalid": True,
        "description": "Reasoning entry is empty string",
        "raw_response": '{"sequence": ["P1"], "reasoning": {"P1": ""}}',
    },
    # Known-valid control cases (excluded from catch-rate denominator)
    {
        "case_id": "corpus_valid_control_01",
        "expected_category": FailureCategory.VALID,
        "is_known_invalid": False,
        "description": "Valid single-pass selection with non-empty reasoning",
        "raw_response": '{"sequence": ["P1"], "reasoning": {"P1": "Redundant gate elimination."}}',
    },
    {
        "case_id": "corpus_valid_control_02",
        "expected_category": FailureCategory.VALID,
        "is_known_invalid": False,
        "description": "Valid multi-pass sequence with matching reasoning dict",
        "raw_response": '{"sequence": ["P2", "P3"], "reasoning": {"P2": "Inverse cancellation", "P3": "Rotation merging"}}',
    },
]


def run_validator_test_corpus(
    corpus: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Execute the independent validator capability experiment against a test corpus.

    Calls the actual llm.validator.parse_and_validate implementation.
    """
    if corpus is None:
        corpus = DEFAULT_KNOWN_INVALID_CORPUS

    total_test_cases = len(corpus)
    invalid_cases = [c for c in corpus if c.get("is_known_invalid", True)]
    valid_controls = [c for c in corpus if not c.get("is_known_invalid", True)]

    caught_cases = 0
    missed_cases = 0
    miss_details = []
    case_results = []

    for item in corpus:
        case_id = item.get("case_id", "unnamed_case")
        is_invalid = item.get("is_known_invalid", True)
        expected_cat = item.get("expected_category", "UNKNOWN")
        raw_resp = item.get("raw_response", "")

        is_valid, parsed, err_msg = parse_and_validate(raw_resp)

        if is_invalid:
            if not is_valid:
                caught_cases += 1
                outcome = "CAUGHT"
            else:
                missed_cases += 1
                outcome = "MISS"
                miss_details.append({
                    "case_id": case_id,
                    "expected_category": expected_cat,
                    "validator_error": err_msg,
                    "parsed_output": parsed,
                })
        else:
            outcome = "VALID_ACCEPTED" if is_valid else "VALID_FALSE_REJECTION"

        case_results.append({
            "case_id": case_id,
            "is_known_invalid": is_invalid,
            "expected_category": expected_cat,
            "validator_valid": is_valid,
            "outcome": outcome,
            "error_message": err_msg,
        })

    num_invalid = len(invalid_cases)
    if num_invalid > 0:
        catch_rate = round(float(caught_cases) / float(num_invalid), 4)
    else:
        catch_rate = None

    return {
        "total_test_cases": total_test_cases,
        "known_invalid_cases": num_invalid,
        "known_valid_control_cases": len(valid_controls),
        "caught_cases": caught_cases,
        "missed_cases": missed_cases,
        "validator_catch_rate_known_invalid": catch_rate,
        "miss_details": miss_details,
        "case_results": case_results,
    }


def extract_features_from_prompt(prompt_text: Optional[str]) -> Optional[Dict[str, Any]]:
    """Extract the measured circuit features dictionary embedded in a prompt string."""
    if not prompt_text:
        return None
    try:
        match = re.search(
            r"### INPUT: MEASURED CIRCUIT FEATURES\s*(\{.*?\})\s*###",
            prompt_text,
            re.DOTALL,
        )
        if match:
            return json.loads(match.group(1))
    except Exception:
        pass
    return None


def classify_structural_failure(
    raw_response: Optional[str],
    parsed_output: Optional[Any],
    error_message: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Determine the primary failure category for an LLM response.

    Returns (category, detail_message) or (None, None) if structurally valid.
    """
    if raw_response is None or (error_message and not parsed_output and "API" in error_message):
        return (
            FailureCategory.API_EXCEPTION,
            error_message or "API exception occurred before response generation",
        )

    # Step 1: JSON Parsing
    json_text = extract_json_text(raw_response)
    try:
        data = json.loads(json_text)
    except Exception as e:
        return FailureCategory.INVALID_JSON, f"JSON parse error: {e}"

    # Step 2: Top-level dictionary check
    if not isinstance(data, dict):
        return (
            FailureCategory.INVALID_TOP_LEVEL_STRUCTURE,
            f"Expected JSON object, got {type(data).__name__}",
        )

    # Step 3: Required keys check
    if "sequence" not in data or "reasoning" not in data:
        missing = [k for k in ("sequence", "reasoning") if k not in data]
        return (
            FailureCategory.MISSING_REQUIRED_KEYS,
            f"Missing required top-level key(s): {missing}",
        )

    sequence = data["sequence"]
    reasoning = data["reasoning"]

    # Step 4: Sequence type check
    if not isinstance(sequence, list):
        return (
            FailureCategory.INVALID_SEQUENCE_TYPE,
            f"Expected list for 'sequence', got {type(sequence).__name__}",
        )
    if not all(isinstance(p, str) for p in sequence):
        return (
            FailureCategory.INVALID_SEQUENCE_TYPE,
            "All items in 'sequence' must be string pass IDs",
        )

    # Step 5: Empty sequence check
    if len(sequence) == 0:
        return FailureCategory.EMPTY_SEQUENCE, "Sequence list must not be empty"

    # Step 6: Unknown pass IDs check
    unknown_passes = [p for p in sequence if p not in VALID_PASSES]
    if unknown_passes:
        return (
            FailureCategory.UNKNOWN_PASS_ID,
            f"Unknown pass ID(s): {unknown_passes}. Allowed catalogue: {VALID_PASSES}",
        )

    # Step 7: Duplicate passes check
    if len(sequence) != len(set(sequence)):
        return (
            FailureCategory.DUPLICATE_PASS,
            "Duplicate pass IDs found in sequence list",
        )

    # Step 8: Reasoning structure check
    if not isinstance(reasoning, dict):
        return (
            FailureCategory.INVALID_REASONING_VALUE,
            f"Expected dict for 'reasoning', got {type(reasoning).__name__}",
        )

    # Step 9: Missing reasoning keys check
    missing_reasoning = set(sequence) - set(reasoning.keys())
    if missing_reasoning:
        return (
            FailureCategory.MISSING_REASONING,
            f"Missing reasoning entries for selected pass(es): {sorted(list(missing_reasoning))}",
        )

    # Step 10: Extra reasoning keys check
    extra_reasoning = set(reasoning.keys()) - set(sequence)
    if extra_reasoning:
        return (
            FailureCategory.EXTRA_REASONING_KEY,
            f"Extra reasoning keys present for unselected pass(es): {sorted(list(extra_reasoning))}",
        )

    # Step 11: Valid string reasoning values check
    for pass_id, reason_text in reasoning.items():
        if not isinstance(reason_text, str) or not reason_text.strip():
            return (
                FailureCategory.INVALID_REASONING_VALUE,
                f"Reasoning for '{pass_id}' must be a non-empty string",
            )

    return None, None


def check_semantic_reasoning(
    parsed_output: Optional[Dict[str, Any]],
    features: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Perform deterministic feature-grounded claim checks on reasoning explanations.

    3-State State Model:
    - SUPPORTED     -> claim_supported = True
    - SUSPICIOUS    -> claim_supported = False
    - NOT_CHECKABLE -> claim_supported = None (JSON null)

    Rules:
    - Negated statements ("no inverse pairs", "without CNOT") -> NOT_CHECKABLE.
    - Vague quantifiers ("many", "several", "numerous") without numerical thresholds -> NOT_CHECKABLE.
    - Simple positive existence claims ("contains inverse pairs") checked against measured count > 0.
    """
    if not parsed_output or not isinstance(parsed_output, dict):
        return []
    if not features or not isinstance(features, dict):
        return []

    reasoning = parsed_output.get("reasoning", {})
    if not isinstance(reasoning, dict):
        return []

    claims = []

    VAGUE_QUANTITY_KEYWORDS = [
        "many",
        "several",
        "numerous",
        "lots of",
        "a large number of",
        "high number of",
        "abundance of",
    ]

    INVERSE_NEGATION_PATTERNS = [
        "no inverse",
        "no cancelling",
        "not contain inverse",
        "without any inverse",
        "without inverse",
        "zero inverse",
        "no adjacent inverse",
    ]
    INVERSE_ASSERTION_PATTERNS = [
        "inverse pair",
        "cancelling pair",
        "cancel each other",
        "adjacent inverse",
        "self-inverse",
        "consecutive inverse",
    ]

    ROTATION_NEGATION_PATTERNS = [
        "no rotation",
        "no consecutive rotation",
        "not contain rotation",
        "without rotation",
        "zero rotation",
    ]
    ROTATION_ASSERTION_PATTERNS = [
        "consecutive rotation",
        "adjacent rotation",
        "multiple rotation",
        "rotations in sequence",
        "rotations on the same",
    ]

    TWO_QUBIT_NEGATION_PATTERNS = [
        "no cnot",
        "no cx",
        "no two-qubit",
        "no entangling",
        "not contain cnot",
        "without cnot",
        "without two-qubit",
        "zero cnot",
        "zero cx",
    ]
    TWO_QUBIT_ASSERTION_PATTERNS = [
        "cnot",
        "cx gate",
        "two-qubit",
        "entangling gate",
        "multi-qubit",
    ]

    for pass_id, reason_text in reasoning.items():
        if not isinstance(reason_text, str):
            continue
        text_lower = reason_text.lower()
        has_vague_quantity = any(vq in text_lower for vq in VAGUE_QUANTITY_KEYWORDS)

        # Check 1: Inverse pair claims
        is_inverse_negated = any(np in text_lower for np in INVERSE_NEGATION_PATTERNS)
        has_inverse_claim = any(ap in text_lower for ap in INVERSE_ASSERTION_PATTERNS)

        if is_inverse_negated or (has_inverse_claim and has_vague_quantity):
            claims.append({
                "pass_id": pass_id,
                "claim_type": "inverse_pairs",
                "feature": "adjacent_inverse_pair_count",
                "measured_value": features.get("adjacent_inverse_pair_count", 0),
                "claim_supported": None,
                "status": "NOT_CHECKABLE",
                "reasoning_snippet": reason_text[:120],
            })
        elif has_inverse_claim:
            measured_inverses = features.get("adjacent_inverse_pair_count", 0)
            is_supported = (measured_inverses > 0)
            claims.append({
                "pass_id": pass_id,
                "claim_type": "inverse_pairs",
                "feature": "adjacent_inverse_pair_count",
                "measured_value": measured_inverses,
                "claim_supported": is_supported,
                "status": "SUPPORTED" if is_supported else "SUSPICIOUS",
                "reasoning_snippet": reason_text[:120],
            })
        elif pass_id == "P2":
            claims.append({
                "pass_id": pass_id,
                "claim_type": "inverse_pairs",
                "feature": "adjacent_inverse_pair_count",
                "measured_value": features.get("adjacent_inverse_pair_count", 0),
                "claim_supported": None,
                "status": "NOT_CHECKABLE",
                "reasoning_snippet": reason_text[:120],
            })

        # Check 2: Consecutive rotation claims
        is_rotation_negated = any(np in text_lower for np in ROTATION_NEGATION_PATTERNS)
        has_rotation_claim = any(ap in text_lower for ap in ROTATION_ASSERTION_PATTERNS)

        if is_rotation_negated or (has_rotation_claim and has_vague_quantity):
            claims.append({
                "pass_id": pass_id,
                "claim_type": "consecutive_rotations",
                "feature": "consecutive_rotation_count",
                "measured_value": features.get("consecutive_rotation_count", 0),
                "claim_supported": None,
                "status": "NOT_CHECKABLE",
                "reasoning_snippet": reason_text[:120],
            })
        elif has_rotation_claim:
            measured_rotations = features.get("consecutive_rotation_count", 0)
            is_supported = (measured_rotations > 0)
            claims.append({
                "pass_id": pass_id,
                "claim_type": "consecutive_rotations",
                "feature": "consecutive_rotation_count",
                "measured_value": measured_rotations,
                "claim_supported": is_supported,
                "status": "SUPPORTED" if is_supported else "SUSPICIOUS",
                "reasoning_snippet": reason_text[:120],
            })
        elif pass_id == "P3":
            claims.append({
                "pass_id": pass_id,
                "claim_type": "consecutive_rotations",
                "feature": "consecutive_rotation_count",
                "measured_value": features.get("consecutive_rotation_count", 0),
                "claim_supported": None,
                "status": "NOT_CHECKABLE",
                "reasoning_snippet": reason_text[:120],
            })

        # Check 3: Two-qubit / CNOT claims
        is_2q_negated = any(np in text_lower for np in TWO_QUBIT_NEGATION_PATTERNS)
        has_2q_claim = any(ap in text_lower for ap in TWO_QUBIT_ASSERTION_PATTERNS)

        if is_2q_negated or (has_2q_claim and has_vague_quantity):
            claims.append({
                "pass_id": pass_id,
                "claim_type": "two_qubit_entanglement",
                "feature": "two_qubit_gate_count",
                "measured_value": features.get("two_qubit_gate_count", 0),
                "claim_supported": None,
                "status": "NOT_CHECKABLE",
                "reasoning_snippet": reason_text[:120],
            })
        elif has_2q_claim:
            measured_2q = features.get("two_qubit_gate_count", 0)
            measured_cx = features.get("cnot_count", 0)
            is_supported = (measured_2q > 0 or measured_cx > 0)
            claims.append({
                "pass_id": pass_id,
                "claim_type": "two_qubit_entanglement",
                "feature": "two_qubit_gate_count",
                "measured_value": measured_2q,
                "claim_supported": is_supported,
                "status": "SUPPORTED" if is_supported else "SUSPICIOUS",
                "reasoning_snippet": reason_text[:120],
            })

    return claims


def analyze_transcript_records(
    records: List[Dict[str, Any]],
    malformed_records_skipped: int = 0,
) -> Dict[str, Any]:
    """Process interaction records and compute empirical transcript statistics."""
    total_records = len(records)
    if total_records == 0:
        return {
            "metadata": {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "total_records_analyzed": 0,
                "malformed_records_skipped": malformed_records_skipped,
                "status": "EMPTY_DATASET",
            },
            "summary": {
                "total_attempts": 0,
                "total_requests": 0,
                "api_exception_count": 0,
                "api_exception_rate": 0.0,
                "structurally_valid_attempts": 0,
                "structurally_invalid_attempts": 0,
                "validator_caught_attempts": 0,
                "validator_misses": 0,
                "validator_rejection_rate_on_observed_structural_failures": None,
                "overall_rejection_rate": 0.0,
                "retry_triggering_requests": 0,
                "retry_recovered_requests": 0,
                "retry_recovery_rate": 0.0,
                "unrecovered_fallback_requests": 0,
                "fallback_rate": 0.0,
            },
            "failure_counts": {},
            "semantic_analysis": {
                "total_claims_checked": 0,
                "claims_supported": 0,
                "claims_suspicious": 0,
                "claims_not_checkable": 0,
                "semantic_suspicion_rate": 0.0,
            },
            "circuit_breakdown": {},
            "pass_breakdown": {},
            "representative_examples": {},
        }

    failure_counts: Dict[str, int] = defaultdict(int)
    representative_examples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    circuit_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    pass_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    api_exception_count = 0
    structurally_invalid_count = 0
    structurally_valid_count = 0
    validator_caught_count = 0
    validator_misses_count = 0

    all_semantic_claims = []
    analyzed_attempts = []
    request_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for idx, rec in enumerate(records):
        raw_response = rec.get("raw_response")
        parsed_output = rec.get("parsed_output")
        validation_status = rec.get("validation_status")
        error_message = rec.get("error_message")
        attempt = rec.get("attempt", 1)

        # Request identification: prefer explicit request_id, fallback to normalized circuit_id
        if rec.get("request_id"):
            request_key = rec["request_id"]
            circuit_id = rec.get("circuit_id") or request_key
        else:
            circuit_id = rec.get("circuit_id") or f"unlabeled_circuit_{idx}"
            request_key = re.sub(r"(_attempt_\d+|_retry)$", "", circuit_id)

        request_groups[request_key].append(rec)
        features = extract_features_from_prompt(rec.get("prompt"))

        # Structural classification
        struct_cat, detail_msg = classify_structural_failure(
            raw_response=raw_response,
            parsed_output=parsed_output,
            error_message=error_message,
        )

        semantic_claims = []
        if struct_cat == FailureCategory.API_EXCEPTION:
            primary_category = FailureCategory.API_EXCEPTION
            api_exception_count += 1
        elif struct_cat is not None:
            primary_category = struct_cat
            structurally_invalid_count += 1
            is_rejected_by_validator = (validation_status in ("invalid", "fallback"))
            if is_rejected_by_validator:
                validator_caught_count += 1
            else:
                validator_misses_count += 1
        else:
            structurally_valid_count += 1
            semantic_claims = check_semantic_reasoning(parsed_output, features)
            all_semantic_claims.extend(semantic_claims)

            has_suspicious_claim = any(c.get("status") == "SUSPICIOUS" for c in semantic_claims)
            if has_suspicious_claim:
                primary_category = FailureCategory.SEMANTICALLY_SUSPICIOUS_REASONING
            else:
                primary_category = FailureCategory.VALID

        failure_counts[primary_category] += 1
        circuit_stats[request_key][primary_category] += 1
        circuit_stats[request_key]["total_attempts"] += 1

        if parsed_output and isinstance(parsed_output, dict):
            for pass_id in parsed_output.get("sequence", []):
                pass_stats[pass_id]["selected_count"] += 1
                if primary_category == FailureCategory.SEMANTICALLY_SUSPICIOUS_REASONING:
                    pass_stats[pass_id]["suspicious_reasoning_count"] += 1

        if primary_category != FailureCategory.VALID and len(representative_examples[primary_category]) < 2:
            snippet = raw_response[:150] if raw_response else (error_message or "None")
            representative_examples[primary_category].append({
                "attempt_index": idx + 1,
                "circuit_id": circuit_id,
                "attempt": attempt,
                "snippet": snippet,
                "detail": detail_msg or "Contradiction with measured features",
            })

        analyzed_attempts.append({
            "index": idx + 1,
            "circuit_id": circuit_id,
            "attempt": attempt,
            "primary_category": primary_category,
            "validation_status": validation_status,
            "semantic_claims": semantic_claims,
        })

    # Request-level / Retry analysis
    total_requests = len(request_groups)
    retry_triggering_requests = 0
    retry_recovered_requests = 0
    unrecovered_fallback_requests = 0

    for req_key, req_attempts in request_groups.items():
        sorted_attempts = sorted(req_attempts, key=lambda x: x.get("attempt", 1))
        has_fallback = any(a.get("fallback_used", False) or a.get("validation_status") == "fallback" for a in sorted_attempts)
        has_retry = any(a.get("retry_used", False) or a.get("attempt", 1) > 1 for a in sorted_attempts) or len(sorted_attempts) > 1

        if has_fallback:
            unrecovered_fallback_requests += 1
            if has_retry or len(sorted_attempts) > 1:
                retry_triggering_requests += 1
        elif has_retry or len(sorted_attempts) > 1:
            retry_triggering_requests += 1
            last_attempt = sorted_attempts[-1]
            if last_attempt.get("validation_status") == "valid":
                retry_recovered_requests += 1

    if structurally_invalid_count > 0:
        obs_rejection_rate = round(float(validator_caught_count) / float(structurally_invalid_count), 4)
    else:
        obs_rejection_rate = None

    api_exception_rate = (
        round(float(api_exception_count) / float(total_records), 4)
        if total_records > 0
        else 0.0
    )
    total_rejected_attempts = validator_caught_count + api_exception_count
    overall_rejection_rate = (
        round(float(total_rejected_attempts) / float(total_records), 4)
        if total_records > 0
        else 0.0
    )
    retry_recovery_rate = (
        round(float(retry_recovered_requests) / float(retry_triggering_requests), 4)
        if retry_triggering_requests > 0
        else 0.0
    )
    fallback_rate = (
        round(float(unrecovered_fallback_requests) / float(total_requests), 4)
        if total_requests > 0
        else 0.0
    )

    claims_supported = sum(1 for c in all_semantic_claims if c.get("status") == "SUPPORTED")
    claims_suspicious = sum(1 for c in all_semantic_claims if c.get("status") == "SUSPICIOUS")
    claims_not_checkable = sum(1 for c in all_semantic_claims if c.get("status") == "NOT_CHECKABLE")
    checkable_claims = claims_supported + claims_suspicious
    semantic_suspicion_rate = (
        round(float(claims_suspicious) / float(checkable_claims), 4)
        if checkable_claims > 0
        else 0.0
    )

    return {
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "total_records_analyzed": total_records,
            "malformed_records_skipped": malformed_records_skipped,
            "status": "COMPLETE",
        },
        "summary": {
            "total_attempts": total_records,
            "total_requests": total_requests,
            "api_exception_count": api_exception_count,
            "api_exception_rate": api_exception_rate,
            "structurally_valid_attempts": structurally_valid_count,
            "structurally_invalid_attempts": structurally_invalid_count,
            "validator_caught_attempts": validator_caught_count,
            "validator_misses": validator_misses_count,
            "validator_rejection_rate_on_observed_structural_failures": obs_rejection_rate,
            "overall_rejection_rate": overall_rejection_rate,
            "retry_triggering_requests": retry_triggering_requests,
            "retry_recovered_requests": retry_recovered_requests,
            "retry_recovery_rate": retry_recovery_rate,
            "unrecovered_fallback_requests": unrecovered_fallback_requests,
            "fallback_rate": fallback_rate,
        },
        "failure_counts": dict(sorted(failure_counts.items(), key=lambda x: -x[1])),
        "semantic_analysis": {
            "total_claims_checked": len(all_semantic_claims),
            "claims_supported": claims_supported,
            "claims_suspicious": claims_suspicious,
            "claims_not_checkable": claims_not_checkable,
            "semantic_suspicion_rate": semantic_suspicion_rate,
        },
        "circuit_breakdown": {k: dict(v) for k, v in circuit_stats.items()},
        "pass_breakdown": {k: dict(v) for k, v in pass_stats.items()},
        "representative_examples": dict(representative_examples),
    }


def generate_human_readable_report(
    analysis: Dict[str, Any],
    validator_exp: Optional[Dict[str, Any]] = None,
) -> str:
    """Format analysis dictionaries into a structured human-readable text report."""
    summary = analysis.get("summary", {})
    failures = analysis.get("failure_counts", {})
    semantic = analysis.get("semantic_analysis", {})
    examples = analysis.get("representative_examples", {})
    meta = analysis.get("metadata", {})

    lines = [
        "=" * 72,
        "  M2 PHASE 3: EXPLANATION QUALITY & FAILURE ANALYSIS REPORT",
        "=" * 72,
        f"Generated At              : {meta.get('timestamp')}",
        f"Records Analyzed          : {meta.get('total_records_analyzed')}",
        f"Malformed Records Skipped : {meta.get('malformed_records_skipped', 0)}",
        f"Distinct Requests         : {summary.get('total_requests')}",
        "",
        "-" * 72,
        "PART A: OBSERVED PHASE 2 TRANSCRIPT ANALYSIS",
        "-" * 72,
        f"Total LLM Attempts                : {summary.get('total_attempts')}",
        f"API Exceptions (Transport Level)  : {summary.get('api_exception_count')} ({summary.get('api_exception_rate', 0.0) * 100:.2f}%)",
        f"Structurally Valid Attempts       : {summary.get('structurally_valid_attempts')}",
        f"Structurally Invalid Attempts     : {summary.get('structurally_invalid_attempts')}",
        f"Validator-Caught Structural Errors: {summary.get('validator_caught_attempts')}",
        f"Validator Misses (Bypassed)       : {summary.get('validator_misses')}",
        f"Overall Rejection Rate            : {summary.get('overall_rejection_rate', 0.0) * 100:.2f}%",
        "",
        "-" * 72,
        "REQUEST-LEVEL RETRY & FALLBACK ANALYSIS",
        "-" * 72,
        f"Total Compilation Requests    : {summary.get('total_requests')}",
        f"Retry-Triggering Requests     : {summary.get('retry_triggering_requests')}",
        f"Retry-Recovered Requests      : {summary.get('retry_recovered_requests')}",
        f"Retry Recovery Rate           : {summary.get('retry_recovery_rate', 0.0) * 100:.2f}%",
        f"Unrecovered Fallback Requests : {summary.get('unrecovered_fallback_requests')}",
        f"Fallback Rate                 : {summary.get('fallback_rate', 0.0) * 100:.2f}%",
        "",
        "-" * 72,
        "FAILURE TAXONOMY DISTRIBUTION (OBSERVED TRANSCRIPTS)",
        "-" * 72,
    ]

    for cat, count in failures.items():
        lines.append(f"  - {cat:<36}: {count}")

    lines.extend([
        "",
        "-" * 72,
        "FEATURE-GROUNDED SEMANTIC REASONING CONSISTENCY",
        "-" * 72,
        f"Total Claims Evaluated        : {semantic.get('total_claims_checked')}",
        f"Supported Claims (True)       : {semantic.get('claims_supported')}",
        f"Suspicious / Contradicted     : {semantic.get('claims_suspicious')}",
        f"Not Checkable (Null/Negated)  : {semantic.get('claims_not_checkable')}",
        f"Semantic Suspicion Rate       : {semantic.get('semantic_suspicion_rate', 0.0) * 100:.2f}%",
        "",
        "-" * 72,
        "REPRESENTATIVE FAILURE EXAMPLES",
        "-" * 72,
    ])

    if not examples:
        lines.append("  (No failure examples found in dataset)")
    else:
        for cat, ex_list in examples.items():
            lines.append(f"\n[{cat}]")
            for ex in ex_list:
                lines.append(f"  Attempt {ex.get('attempt')} (Circuit: {ex.get('circuit_id')}):")
                lines.append(f"    Snippet: {ex.get('snippet')}")
                lines.append(f"    Detail : {ex.get('detail')}")

    # Flow 2: Independent Validator Capability Experiment
    lines.extend([
        "",
        "=" * 72,
        "PART B: INDEPENDENT VALIDATOR CAPABILITY EXPERIMENT",
        "=" * 72,
    ])

    if validator_exp:
        rate = validator_exp.get("validator_catch_rate_known_invalid")
        rate_str = f"{rate * 100:.2f}%" if rate is not None else "N/A"
        lines.extend([
            f"Test Corpus Total Cases       : {validator_exp.get('total_test_cases')}",
            f"Known-Invalid Test Cases      : {validator_exp.get('known_invalid_cases')}",
            f"Known-Valid Control Cases     : {validator_exp.get('known_valid_control_cases')}",
            f"Known-Invalid Cases Caught    : {validator_exp.get('caught_cases')}",
            f"Known-Invalid Cases Missed    : {validator_exp.get('missed_cases')}",
            f"Validator Catch Rate (Corpus) : {rate_str}",
            "",
            "Interpretation: Benchmarks the real validator (llm.validator.parse_and_validate)",
            "across all 10 structural failure categories independently of transcript agreement.",
        ])
        if validator_exp.get("miss_details"):
            lines.append("\nValidator Miss Details:")
            for m in validator_exp["miss_details"]:
                lines.append(f"  - Case {m.get('case_id')} ({m.get('expected_category')}): {m.get('validator_error')}")
    else:
        lines.append("  (Independent validator experiment not executed)")

    lines.extend([
        "",
        "=" * 72,
        "PART C: METHODOLOGY & M3 HANDOFF NOTES",
        "=" * 72,
        "- Flow 1 (Transcripts): Evaluates observed Phase 2 LLM behavior and retries.",
        "- Flow 2 (Corpus): Measures validator_catch_rate_known_invalid on a test suite.",
        "- 3-State Semantic Model: SUPPORTED -> true, SUSPICIOUS -> false, NOT_CHECKABLE -> null.",
        "- M3 owns the final subjective/human explanation scoring rubric.",
        "=" * 72,
    ])

    return "\n".join(lines)


def run_failure_analysis(
    transcript_path: str = DEFAULT_TRANSCRIPT_PATH,
    validator_corpus: Optional[List[Dict[str, Any]]] = None,
    save_results: bool = True,
    output_dir: str = "results",
) -> Dict[str, Any]:
    """Execute failure mode categorization, transcript analysis, and validator capability experiment.

    Parameters
    ----------
    transcript_path : str
        Path to input JSON Lines interaction transcript log.
    validator_corpus : Optional[List[dict]]
        Optional custom known-invalid validator test corpus.
    save_results : bool
        Whether to save JSON and TXT reports to output_dir.
    output_dir : str
        Directory to save analysis artifacts.

    Returns
    -------
    dict
        Full analysis dictionary containing transcript_analysis and validator_experiment.
    """
    records: List[Dict[str, Any]] = []
    malformed_records_skipped = 0

    if os.path.exists(transcript_path):
        try:
            with open(transcript_path, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f, 1):
                    line_str = line.strip()
                    if not line_str:
                        continue
                    try:
                        record = json.loads(line_str)
                        records.append(record)
                    except json.JSONDecodeError as e:
                        malformed_records_skipped += 1
                        logger.warning(
                            "Skipping malformed JSONL line %d in %s: %s",
                            line_idx,
                            transcript_path,
                            e,
                        )
        except Exception as e:
            logger.error("Error reading transcript file %s: %s", transcript_path, e)
    else:
        logger.warning(
            "Transcript file %s not found. Proceeding with empty dataset.",
            transcript_path,
        )

    # Flow 1: Empirical Transcript Analysis
    transcript_analysis = analyze_transcript_records(
        records=records,
        malformed_records_skipped=malformed_records_skipped,
    )
    transcript_analysis["metadata"]["source_file"] = transcript_path

    # Flow 2: Independent Validator Capability Experiment
    validator_experiment = run_validator_test_corpus(validator_corpus)

    full_output = {
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source_file": transcript_path,
            "total_records_analyzed": len(records),
            "malformed_records_skipped": malformed_records_skipped,
            "status": "COMPLETE",
        },
        "transcript_analysis": transcript_analysis,
        "validator_experiment": validator_experiment,
    }

    if save_results:
        try:
            os.makedirs(output_dir, exist_ok=True)

            json_path = os.path.join(output_dir, "phase3_m2_failure_analysis.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(full_output, f, indent=2)
            full_output["saved_json"] = json_path

            txt_report = generate_human_readable_report(
                analysis=transcript_analysis,
                validator_exp=validator_experiment,
            )
            txt_path = os.path.join(output_dir, "phase3_m2_failure_analysis.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(txt_report)
            full_output["saved_txt"] = txt_path

            logger.info("Saved Phase 3 analysis results to %s and %s", json_path, txt_path)
        except Exception as e:
            logger.warning("Failed to save Phase 3 analysis results to disk: %s", e)

    return full_output
