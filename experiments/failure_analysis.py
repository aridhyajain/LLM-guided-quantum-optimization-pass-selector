"""Phase 3 M2: Explanation Quality & LLM Failure Analysis.

Analyzes Phase 2 LLM interaction transcripts, categorizes failure modes,
measures validator catch rate (excluding API exceptions), evaluates retry recovery,
and checks feature-grounded semantic reasoning consistency without making live API calls.
"""

from collections import Counter, defaultdict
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

    Rules:
    - Negated statements ("no inverse pairs", "without CNOT") -> NOT_CHECKABLE.
    - Vague quantifiers ("many", "several", "numerous") without numerical thresholds -> NOT_CHECKABLE.
    - Simple positive existence claims ("contains inverse pairs") checked against measured count > 0.
      If count == 0 -> SUSPICIOUS; if count > 0 -> SUPPORTED.

    Returns list of checked claim dictionaries.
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
                "claim_supported": True,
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
                "claim_supported": True,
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
                "claim_supported": True,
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
                "claim_supported": True,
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
                "claim_supported": True,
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
    """Process interaction records and compute failure, catch-rate, retry, and semantic statistics.

    Important methodology notes:
    - API_EXCEPTION events occur during transport before the validator sees the response;
      they are reported separately and strictly excluded from the validator catch rate.
    - If there are zero structural failures reaching the validator, validator_catch_rate is None (N/A).
    """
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
                "validator_catch_rate": None,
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
        circuit_id = rec.get("circuit_id") or f"unlabeled_circuit_{idx}"
        attempt = rec.get("attempt", 1)

        request_key = re.sub(r"_attempt_\d+$", "", circuit_id)
        request_groups[request_key].append(rec)

        features = extract_features_from_prompt(rec.get("prompt"))

        # Step 1: Structural failure classification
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

    # Step 2: Request-level / Retry analysis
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

    # Step 3: Compute Rates
    if structurally_invalid_count > 0:
        validator_catch_rate = round(float(validator_caught_count) / float(structurally_invalid_count), 4)
    else:
        validator_catch_rate = None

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

    # Step 4: Semantic claim statistics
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
            "validator_catch_rate": validator_catch_rate,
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


def generate_human_readable_report(analysis: Dict[str, Any]) -> str:
    """Format an analysis dictionary into a structured human-readable text report."""
    summary = analysis.get("summary", {})
    failures = analysis.get("failure_counts", {})
    semantic = analysis.get("semantic_analysis", {})
    examples = analysis.get("representative_examples", {})
    meta = analysis.get("metadata", {})

    catch_rate_val = summary.get("validator_catch_rate")
    if catch_rate_val is None:
        catch_rate_str = "N/A (0 structural failures reaching validator)"
    else:
        catch_rate_str = f"{catch_rate_val * 100:.2f}%"

    lines = [
        "=" * 70,
        "  M2 PHASE 3: EXPLANATION QUALITY & FAILURE ANALYSIS REPORT",
        "=" * 70,
        f"Generated At              : {meta.get('timestamp')}",
        f"Records Analyzed          : {meta.get('total_records_analyzed')}",
        f"Malformed Records Skipped : {meta.get('malformed_records_skipped', 0)}",
        f"Distinct Requests         : {summary.get('total_requests')}",
        "",
        "-" * 70,
        "1. ATTEMPT-LEVEL STRUCTURAL VALIDATION & CATCH RATE",
        "-" * 70,
        f"Total LLM Attempts                : {summary.get('total_attempts')}",
        f"API Exceptions (Transport Level)  : {summary.get('api_exception_count')} ({summary.get('api_exception_rate', 0.0) * 100:.2f}%)",
        f"Structurally Valid Attempts       : {summary.get('structurally_valid_attempts')}",
        f"Structurally Invalid Attempts     : {summary.get('structurally_invalid_attempts')}",
        f"Validator-Caught Structural Errors: {summary.get('validator_caught_attempts')}",
        f"Validator Misses (Bypassed)       : {summary.get('validator_misses')}",
        f"Validator Catch Rate              : {catch_rate_str}",
        f"Overall Rejection Rate            : {summary.get('overall_rejection_rate', 0.0) * 100:.2f}%",
        "",
        "-" * 70,
        "2. REQUEST-LEVEL RETRY & FALLBACK ANALYSIS",
        "-" * 70,
        f"Total Compilation Requests    : {summary.get('total_requests')}",
        f"Retry-Triggering Requests     : {summary.get('retry_triggering_requests')}",
        f"Retry-Recovered Requests      : {summary.get('retry_recovered_requests')}",
        f"Retry Recovery Rate           : {summary.get('retry_recovery_rate', 0.0) * 100:.2f}%",
        f"Unrecovered Fallback Requests : {summary.get('unrecovered_fallback_requests')}",
        f"Fallback Rate                 : {summary.get('fallback_rate', 0.0) * 100:.2f}%",
        "",
        "-" * 70,
        "3. FAILURE TAXONOMY DISTRIBUTION",
        "-" * 70,
    ]

    for cat, count in failures.items():
        lines.append(f"  - {cat:<36}: {count}")

    lines.extend([
        "",
        "-" * 70,
        "4. FEATURE-GROUNDED SEMANTIC REASONING CONSISTENCY",
        "-" * 70,
        f"Total Claims Evaluated        : {semantic.get('total_claims_checked')}",
        f"Supported Claims              : {semantic.get('claims_supported')}",
        f"Suspicious / Contradicted     : {semantic.get('claims_suspicious')}",
        f"Not Checkable (General text)  : {semantic.get('claims_not_checkable')}",
        f"Semantic Suspicion Rate       : {semantic.get('semantic_suspicion_rate', 0.0) * 100:.2f}%",
        "",
        "-" * 70,
        "5. REPRESENTATIVE FAILURE EXAMPLES",
        "-" * 70,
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

    lines.extend([
        "",
        "=" * 70,
        "6. METHODOLOGY & M3 HANDOFF NOTES",
        "=" * 70,
        "- Validator Catch Rate = caught_structural_failures / all_structural_failures.",
        "- API_EXCEPTION events are reported separately and excluded from structural catch rate.",
        "- Negated claims ('no inverse pairs') and vague quantifiers ('many') are marked NOT_CHECKABLE.",
        "- M3 owns the final subjective/human explanation scoring and rubric.",
        "=" * 70,
    ])

    return "\n".join(lines)


def run_failure_analysis(
    transcript_path: str = DEFAULT_TRANSCRIPT_PATH,
    save_results: bool = True,
    output_dir: str = "results",
) -> Dict[str, Any]:
    """Execute failure mode categorization and catch-rate analysis on transcripts.

    Parameters
    ----------
    transcript_path : str
        Path to input JSON Lines interaction transcript log.
    save_results : bool
        Whether to save JSON and TXT reports to output_dir.
    output_dir : str
        Directory to save analysis artifacts.

    Returns
    -------
    dict
        Full analysis dictionary.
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

    analysis = analyze_transcript_records(
        records=records,
        malformed_records_skipped=malformed_records_skipped,
    )
    analysis["metadata"]["source_file"] = transcript_path

    if save_results:
        try:
            os.makedirs(output_dir, exist_ok=True)

            json_path = os.path.join(output_dir, "phase3_m2_failure_analysis.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(analysis, f, indent=2)
            analysis["saved_json"] = json_path

            txt_report = generate_human_readable_report(analysis)
            txt_path = os.path.join(output_dir, "phase3_m2_failure_analysis.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(txt_report)
            analysis["saved_txt"] = txt_path

            logger.info("Saved Phase 3 analysis results to %s and %s", json_path, txt_path)
        except Exception as e:
            logger.warning("Failed to save Phase 3 analysis results to disk: %s", e)

    return analysis
