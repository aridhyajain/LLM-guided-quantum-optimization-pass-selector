"""Validate structured LLM pass-selection output."""

import json
import re
from typing import Any, Optional, Tuple

from llm.prompt import PASS_CATALOGUE

VALID_PASSES = set(PASS_CATALOGUE.keys())


def validate_sequence(sequence: Any) -> Tuple[bool, str]:
    """Validate that the pass sequence is a non-empty list of unique valid pass IDs.

    Parameters
    ----------
    sequence : Any
        The sequence object to validate.

    Returns
    -------
    Tuple[bool, str]
        (True, "Valid pass sequence.") if valid, or (False, <reason>) if invalid.
    """
    if not isinstance(sequence, list):
        return False, f"Sequence must be a list, got {type(sequence).__name__}."

    if len(sequence) == 0:
        return False, "Sequence must be a non-empty list."

    for item in sequence:
        if not isinstance(item, str):
            return False, f"Sequence elements must be strings, found {type(item).__name__}: {item}."

    invalid = [p for p in sequence if p not in VALID_PASSES]
    if invalid:
        return False, f"Unknown pass ID(s): {invalid}. Allowed passes: {sorted(list(VALID_PASSES))}."

    # Check for duplicate passes in the sequence
    if len(sequence) != len(set(sequence)):
        duplicates = [p for p in set(sequence) if sequence.count(p) > 1]
        return False, f"Duplicate pass(es) in sequence are not permitted: {duplicates}."

    return True, "Valid pass sequence."


def validate_response(response: Any) -> Tuple[bool, str]:
    """Validate top-level structure, sequence, and reasoning in a parsed LLM response.

    Ensures that:
    1. Top-level response is a non-empty dictionary.
    2. Required 'sequence' and 'reasoning' fields are present.
    3. 'sequence' is a valid list of unique pass IDs in VALID_PASSES.
    4. 'reasoning' keys EXACTLY match the selected passes in 'sequence' (no missing, no extra).
    5. Each reasoning value is a non-empty string.

    Parameters
    ----------
    response : Any
        The parsed JSON dictionary from the LLM.

    Returns
    -------
    Tuple[bool, str]
        (True, "Valid LLM response.") if valid, or (False, <reason>) if invalid.
    """
    if response is None:
        return False, "Response is None."

    if not isinstance(response, dict):
        return False, f"Top-level response must be a dictionary/object, got {type(response).__name__}."

    if len(response) == 0:
        return False, "Response dictionary is empty."

    if "sequence" not in response:
        return False, "Response is missing required 'sequence' field."

    seq_valid, seq_msg = validate_sequence(response["sequence"])
    if not seq_valid:
        return False, f"Sequence validation failed: {seq_msg}"

    if "reasoning" not in response:
        return False, "Response is missing required 'reasoning' field."

    reasoning = response["reasoning"]
    if not isinstance(reasoning, dict):
        return False, f"'reasoning' field must be an object/dict, got {type(reasoning).__name__}."

    sequence = response["sequence"]
    seq_set = set(sequence)

    # Check for missing reasoning entries for selected passes
    for pass_id in sequence:
        if pass_id not in reasoning:
            return False, f"Missing reasoning entry for selected pass '{pass_id}'."

    # Check for extra reasoning entries for passes not in sequence
    extra_keys = [k for k in reasoning.keys() if k not in seq_set]
    if extra_keys:
        return (
            False,
            f"Extra reasoning entry for unselected pass(es): {extra_keys}. "
            f"Reasoning keys must exactly match the selected pass sequence.",
        )

    # Check that each reasoning value is a valid non-empty string
    for pass_id in sequence:
        reason_val = reasoning[pass_id]
        if not isinstance(reason_val, str):
            return (
                False,
                f"Reasoning for pass '{pass_id}' must be a string, got {type(reason_val).__name__}.",
            )

        if not reason_val.strip():
            return False, f"Reasoning for pass '{pass_id}' must not be empty or whitespace."

    return True, "Valid LLM response."


def extract_json_text(raw_text: str) -> str:
    """Extract clean JSON text from raw LLM output, stripping markdown code fences if present.

    Parameters
    ----------
    raw_text : str
        The raw text string from the LLM.

    Returns
    -------
    str
        Cleaned text ready for json.loads.
    """
    text = raw_text.strip()
    # Match ```json ... ``` or ``` ... ``` code blocks
    markdown_pattern = r"^```(?:json)?\s*\n?([\s\S]*?)\n?```$"
    match = re.match(markdown_pattern, text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def parse_and_validate(raw_text: str) -> Tuple[bool, Optional[dict], str]:
    """Parse raw LLM output text as JSON and validate its schema.

    Parameters
    ----------
    raw_text : str
        The raw response string returned by the LLM.

    Returns
    -------
    Tuple[bool, Optional[dict], str]
        (is_valid, parsed_dict, message)
        If valid: (True, parsed_dict, "Valid LLM response.")
        If invalid: (False, parsed_dict_or_None, error_description)
    """
    if not isinstance(raw_text, str):
        return False, None, f"Expected raw text to be string, got {type(raw_text).__name__}."

    cleaned_text = extract_json_text(raw_text)
    try:
        parsed = json.loads(cleaned_text)
    except json.JSONDecodeError as e:
        return False, None, f"Malformed JSON: {e}"

    is_valid, msg = validate_response(parsed)
    if not is_valid:
        return False, parsed if isinstance(parsed, dict) else None, msg

    return True, parsed, "Valid LLM response."
