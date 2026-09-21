"""OpenAI API client with validation, single retry, logging, and baseline fallback."""

import logging
import os
from typing import Any, Dict, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore

from llm.logger import LLMLogger
from llm.prompt import SYSTEM_PROMPT, build_prompt
from llm.validator import parse_and_validate

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
DEFAULT_TEMPERATURE = 0.0
BASELINE_SEQUENCE = ["P1", "P2", "P3", "P4", "P5", "P6"]
BASELINE_REASONING = {
    "P1": "Baseline fallback: Redundant Gate Removal",
    "P2": "Baseline fallback: Inverse Gate Cancellation",
    "P3": "Baseline fallback: Rotation Gate Merging",
    "P4": "Baseline fallback: Gate Pattern Simplification",
    "P5": "Baseline fallback: Circuit Depth Reduction",
    "P6": "Baseline fallback: Unnecessary Operation Removal",
}


def get_baseline_fallback(
    reason: str = "Fallback to baseline pipeline",
) -> Dict[str, Any]:
    """Return deterministic baseline pass sequence and reasoning.

    Parameters
    ----------
    reason : str
        The underlying reason why fallback was triggered.

    Returns
    -------
    dict
        Dictionary with baseline sequence, reasoning, and metadata.
    """
    return {
        "sequence": list(BASELINE_SEQUENCE),
        "reasoning": dict(BASELINE_REASONING),
        "source": "baseline_fallback",
        "fallback_reason": reason,
    }


class LLMClient:
    """Client for querying OpenAI to select and order quantum optimization passes."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        client: Optional[Any] = None,
        log_path: Optional[str] = None,
    ):
        """Initialize LLMClient.

        Parameters
        ----------
        api_key : Optional[str]
            OpenAI API key. If None, reads from OPENAI_API_KEY environment variable.
        model : Optional[str]
            Model name to use. Defaults to DEFAULT_MODEL (or OPENAI_MODEL env var).
        temperature : float
            Sampling temperature. Defaults to 0.0 for deterministic outputs.
        client : Optional[Any]
            Pre-configured OpenAI client (useful for unit testing and dependency injection).
        log_path : Optional[str]
            Optional path to interaction log file (defaults to results/llm_transcripts.jsonl).
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or DEFAULT_MODEL
        self.temperature = temperature
        self._client = client
        self.logger = LLMLogger(log_path=log_path) if log_path else LLMLogger()

    def _get_client(self) -> Any:
        """Instantiate or return the OpenAI client instance."""
        if self._client is not None:
            return self._client

        if not self.api_key:
            raise ValueError(
                "OpenAI API key is missing. Set OPENAI_API_KEY in environment or .env file."
            )

        if OpenAI is None:
            raise ImportError(
                "openai package is not installed. Please install requirements."
            )

        self._client = OpenAI(api_key=self.api_key)
        return self._client

    def _execute_api_call(self, prompt: str) -> str:
        """Send a single completion request to OpenAI with JSON response format."""
        client = self._get_client()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content

    def select_passes(
        self, features: dict, circuit_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Select quantum optimization passes for given circuit features with retry, logging & fallback.

        The execution flow:
        1. Build prompt from circuit features.
        2. Attempt 1: Call OpenAI API, parse & validate JSON response, log attempt.
        3. If valid -> return result.
        4. If invalid or API exception -> log error, Retry ONCE (Attempt 2).
        5. If Attempt 2 valid -> log and return result.
        6. If Attempt 2 fails -> log fallback event, return deterministic baseline fallback.

        Parameters
        ----------
        features : dict
            Circuit structural features dictionary.
        circuit_id : Optional[str]
            Optional identifier for circuit metadata tracking in logs.

        Returns
        -------
        dict
            Dictionary containing 'sequence', 'reasoning', and 'source'.
        """
        prompt = build_prompt(features)
        last_error = ""

        for attempt in range(
            1, 3
        ):  # Attempt 1, then exactly one retry (Attempt 2)
            try:
                raw_output = self._execute_api_call(prompt)
                is_valid, parsed, msg = parse_and_validate(raw_output)

                if is_valid and parsed is not None:
                    self.logger.log(
                        model=self.model,
                        prompt=prompt,
                        raw_response=raw_output,
                        parsed_output=parsed,
                        validation_status="valid",
                        attempt=attempt,
                        retry_used=(attempt > 1),
                        fallback_used=False,
                        circuit_id=circuit_id,
                    )
                    return {
                        "sequence": parsed["sequence"],
                        "reasoning": parsed["reasoning"],
                        "source": "llm",
                        "attempts": attempt,
                    }

                last_error = f"Validation failed on attempt {attempt}: {msg}"
                logger.warning(last_error)
                self.logger.log(
                    model=self.model,
                    prompt=prompt,
                    raw_response=raw_output,
                    parsed_output=parsed,
                    validation_status="invalid",
                    attempt=attempt,
                    retry_used=(attempt > 1),
                    fallback_used=False,
                    error_message=msg,
                    circuit_id=circuit_id,
                )

            except Exception as e:
                last_error = f"API/Execution error on attempt {attempt}: {e}"
                logger.warning(last_error)
                self.logger.log(
                    model=self.model,
                    prompt=prompt,
                    raw_response=None,
                    parsed_output=None,
                    validation_status="invalid",
                    attempt=attempt,
                    retry_used=(attempt > 1),
                    fallback_used=False,
                    error_message=str(e),
                    circuit_id=circuit_id,
                )

        logger.error(
            "Both LLM attempts failed. Falling back to baseline pass sequence. Reason: %s",
            last_error,
        )
        fallback = get_baseline_fallback(reason=last_error)
        self.logger.log(
            model=self.model,
            prompt=prompt,
            raw_response=None,
            parsed_output=fallback,
            validation_status="fallback",
            attempt=2,
            retry_used=True,
            fallback_used=True,
            error_message=last_error,
            circuit_id=circuit_id,
        )
        return fallback


def select_passes(
    features: dict,
    client: Optional[Any] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    circuit_id: Optional[str] = None,
    log_path: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
) -> Dict[str, Any]:
    """Convenience functional interface to select optimization passes.

    Parameters
    ----------
    features : dict
        Extracted circuit features.
    client : Optional[Any]
        Optional custom OpenAI client instance.
    model : Optional[str]
        Optional model name override.
    api_key : Optional[str]
        Optional API key override.
    circuit_id : Optional[str]
        Optional circuit identifier for logging.
    log_path : Optional[str]
        Optional custom log file path.
    temperature : float
        Sampling temperature (defaults to DEFAULT_TEMPERATURE = 0.0).

    Returns
    -------
    dict
        Structured pass selection dictionary with 'sequence' and 'reasoning'.
    """
    llm_client = LLMClient(
        api_key=api_key,
        model=model,
        temperature=temperature,
        client=client,
        log_path=log_path,
    )
    return llm_client.select_passes(features, circuit_id=circuit_id)
