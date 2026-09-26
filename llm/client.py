"""Gemini API client with validation, single retry, logging, and baseline fallback."""

import logging
import os
from typing import Any, Dict, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from llm.logger import LLMLogger
from llm.prompt import PASS_CATALOGUE, SYSTEM_PROMPT, build_prompt
from llm.validator import parse_and_validate

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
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


def build_response_schema() -> types.Schema:
    """Build the Gemini response schema for the {"sequence", "reasoning"} contract.

    Constrains decoding so that "sequence" is a non-empty array of known pass
    IDs (enum over PASS_CATALOGUE) and "reasoning" is an object of per-pass
    strings. The schema cannot express "reasoning keys exactly match sequence"
    or "no duplicate passes", so llm/validator.py still enforces those.

    Returns
    -------
    types.Schema
        Schema object passed as GenerateContentConfig.response_schema.
    """
    pass_ids = list(PASS_CATALOGUE.keys())
    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "sequence": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(type=types.Type.STRING, enum=pass_ids),
                min_items=1,
            ),
            "reasoning": types.Schema(
                type=types.Type.OBJECT,
                properties={
                    pass_id: types.Schema(type=types.Type.STRING)
                    for pass_id in pass_ids
                },
                property_ordering=pass_ids,
            ),
        },
        required=["sequence", "reasoning"],
        property_ordering=["sequence", "reasoning"],
    )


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
    """Client for querying Gemini to select and order quantum optimization passes."""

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
            Gemini API key. If None, reads from GEMINI_API_KEY environment variable.
        model : Optional[str]
            Model name to use. Defaults to DEFAULT_MODEL (or GEMINI_MODEL env var).
        temperature : float
            Sampling temperature. Defaults to 0.0 for deterministic outputs.
        client : Optional[Any]
            Pre-configured google.genai.Client (useful for unit testing and dependency injection).
        log_path : Optional[str]
            Optional path to interaction log file (defaults to results/llm_transcripts.jsonl).
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or DEFAULT_MODEL
        self.temperature = temperature
        self._client = client
        self.logger = LLMLogger(log_path=log_path) if log_path else LLMLogger()

    def _get_client(self) -> Any:
        """Instantiate or return the google.genai client instance."""
        if self._client is not None:
            return self._client

        if not self.api_key:
            raise ValueError(
                "Gemini API key is missing. Set GEMINI_API_KEY in environment or .env file."
            )

        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _execute_api_call(self, prompt: str) -> Optional[str]:
        """Send a single generate_content request to Gemini with schema-constrained JSON output."""
        client = self._get_client()
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=build_response_schema(),
            # No tools are passed, so AFC has nothing to do; disabling it skips
            # the SDK's AFC code path and its per-process "Direct use of
            # automatic function calling (AFC) ..." warning.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )
        # .text is None when Gemini returns no text part (e.g. a safety block);
        # parse_and_validate rejects non-str input, which triggers the retry.
        return response.text

    def select_passes(
        self, features: dict, circuit_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Select quantum optimization passes for given circuit features with retry, logging & fallback.

        The execution flow:
        1. Build prompt from circuit features.
        2. Attempt 1: Call Gemini API, parse & validate JSON response, log attempt.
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
                # genai_errors.APIError is an HTTP error returned by Gemini
                # (ClientError 4xx, incl. 429 free-tier rate limits; ServerError
                # 5xx). Anything else is a transport error (httpx), a missing
                # API key, or an unexpected SDK failure -- all retried the same way.
                if isinstance(e, genai_errors.APIError):
                    last_error = f"Gemini API error (HTTP {e.code}) on attempt {attempt}: {e}"
                else:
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
        Optional custom google.genai.Client instance.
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
