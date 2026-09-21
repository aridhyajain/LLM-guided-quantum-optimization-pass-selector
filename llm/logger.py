"""Structured interaction logger for LLM queries, retries, and fallback events."""

from datetime import datetime, timezone
import json
import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_LOG_PATH = os.path.join("results", "llm_transcripts.jsonl")


class LLMLogger:
    """Handles structured append-only logging of LLM requests and responses."""

    def __init__(self, log_path: str = DEFAULT_LOG_PATH):
        """Initialize LLMLogger.

        Parameters
        ----------
        log_path : str
            File path for the JSON Lines interaction transcript log.
        """
        self.log_path = log_path

    def log(
        self,
        model: str,
        prompt: str,
        raw_response: Optional[str],
        parsed_output: Optional[Dict[str, Any]],
        validation_status: str,
        attempt: int = 1,
        retry_used: bool = False,
        fallback_used: bool = False,
        error_message: Optional[str] = None,
        circuit_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Append an interaction record to the JSONL log file.

        Parameters
        ----------
        model : str
            Model identifier used for the query.
        prompt : str
            The prompt string sent to the model.
        raw_response : Optional[str]
            The raw text returned by the model.
        parsed_output : Optional[dict]
            The validated/parsed dictionary or None if invalid.
        validation_status : str
            Status string ('valid' or 'invalid').
        attempt : int
            Attempt index (1 for initial, 2 for retry).
        retry_used : bool
            Whether this record corresponds to or followed a retry attempt.
        fallback_used : bool
            Whether baseline fallback was ultimately triggered.
        error_message : Optional[str]
            Error details if validation or execution failed.
        circuit_id : Optional[str]
            Optional identifier for the quantum circuit under optimization.
        metadata : Optional[dict]
            Additional optional non-sensitive metadata.

        Returns
        -------
        bool
            True if log was written successfully, False otherwise (fail-safe).
        """
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "circuit_id": circuit_id,
            "attempt": attempt,
            "retry_used": retry_used,
            "fallback_used": fallback_used,
            "validation_status": validation_status,
            "error_message": error_message,
            "prompt": prompt,
            "raw_response": raw_response,
            "parsed_output": parsed_output,
        }

        if metadata:
            record["metadata"] = metadata

        try:
            log_dir = os.path.dirname(self.log_path)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)

            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            return True
        except Exception as e:
            # Non-fatal: Logging failure must never crash compiler pass selection
            logger.warning(
                "Failed to write LLM interaction log to %s: %s", self.log_path, e
            )
            return False


def log_llm_interaction(
    model: str,
    prompt: str,
    raw_response: Optional[str],
    parsed_output: Optional[Dict[str, Any]],
    validation_status: str,
    attempt: int = 1,
    retry_used: bool = False,
    fallback_used: bool = False,
    error_message: Optional[str] = None,
    circuit_id: Optional[str] = None,
    log_path: str = DEFAULT_LOG_PATH,
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """Convenience function to log an LLM interaction record."""
    logger_instance = LLMLogger(log_path=log_path)
    return logger_instance.log(
        model=model,
        prompt=prompt,
        raw_response=raw_response,
        parsed_output=parsed_output,
        validation_status=validation_status,
        attempt=attempt,
        retry_used=retry_used,
        fallback_used=fallback_used,
        error_message=error_message,
        circuit_id=circuit_id,
        metadata=metadata,
    )
