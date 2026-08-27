"""Validate structured LLM pass-selection output."""

VALID_PASSES = {"P1", "P2", "P3", "P4", "P5", "P6"}

def validate_sequence(sequence):
    if not isinstance(sequence, list) or not sequence:
        return False, "Sequence must be a non-empty list."

    invalid = [p for p in sequence if p not in VALID_PASSES]
    if invalid:
        return False, f"Unknown pass(es): {invalid}"

    return True, "Valid pass sequence."
