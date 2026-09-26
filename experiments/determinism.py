"""Determinism evaluation experiment for LLM quantum pass selection."""

from collections import Counter
from datetime import datetime, timezone
import json
import logging
import os
from typing import Any, Dict, List, Optional

from llm.client import DEFAULT_MODEL, DEFAULT_TEMPERATURE, select_passes

logger = logging.getLogger(__name__)


def calculate_determinism_metrics(
    sequences: List[List[str]],
) -> Dict[str, Any]:
    """Compute statistical determinism metrics over a collection of pass sequences.

    Parameters
    ----------
    sequences : List[List[str]]
        List of returned pass sequence lists.

    Returns
    -------
    dict
        Dictionary containing number_of_runs, number_of_unique_sequences,
        most_common_sequence, exact_match_rate, and unique_sequence_counts.
    """
    total_runs = len(sequences)
    if total_runs == 0:
        return {
            "number_of_runs": 0,
            "number_of_unique_sequences": 0,
            "most_common_sequence": [],
            "exact_match_rate": 0.0,
            "unique_sequence_counts": {},
        }

    # Convert list of lists to list of tuples for hashing/counting
    tuple_seqs = [tuple(seq) for seq in sequences]
    counts = Counter(tuple_seqs)

    most_common_tuple, most_common_count = counts.most_common(1)[0]
    most_common_seq = list(most_common_tuple)
    exact_match_rate = round(float(most_common_count) / float(total_runs), 4)

    # Stringified count mapping for JSON serialization
    serialized_counts = {
        json.dumps(list(k)): v for k, v in counts.most_common()
    }

    return {
        "number_of_runs": total_runs,
        "number_of_unique_sequences": len(counts),
        "most_common_sequence": most_common_seq,
        "exact_match_rate": exact_match_rate,
        "unique_sequence_counts": serialized_counts,
    }


def run_determinism_experiment(
    features: dict,
    n_runs: int = 10,
    client: Optional[Any] = None,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    circuit_id: str = "circuit",
    save_results: bool = True,
    output_dir: str = "results",
) -> Dict[str, Any]:
    """Run an empirical determinism test by querying the LLM repeatedly on identical features.

    Parameters
    ----------
    features : dict
        The circuit features dictionary.
    n_runs : int
        Number of repeated queries to execute.
    client : Optional[Any]
        Optional custom or mock google.genai client.
    model : str
        Model identifier.
    temperature : float
        Sampling temperature (default 0.0).
    circuit_id : str
        Identifier for the circuit.
    save_results : bool
        Whether to save the JSON results file to output_dir.
    output_dir : str
        Directory to save experiment output.

    Returns
    -------
    dict
        Full experiment summary including configuration, metrics, and per-run records.
    """
    runs_data: List[Dict[str, Any]] = []
    sequences: List[List[str]] = []

    for i in range(1, n_runs + 1):
        result = select_passes(
            features=features,
            client=client,
            model=model,
            temperature=temperature,
            circuit_id=f"{circuit_id}_run_{i}",
        )
        seq = result.get("sequence", [])
        sequences.append(seq)
        runs_data.append({
            "run_index": i,
            "sequence": seq,
            "source": result.get("source"),
            "attempts": result.get("attempts", 1),
            "reasoning": result.get("reasoning", {}),
        })

    metrics = calculate_determinism_metrics(sequences)

    timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    experiment_summary = {
        "experiment": "determinism",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "circuit_id": circuit_id,
        "model": model,
        "temperature": temperature,
        "features": features,
        "metrics": metrics,
        "runs": runs_data,
    }

    if save_results:
        try:
            os.makedirs(output_dir, exist_ok=True)
            filename = f"determinism_{circuit_id}_{timestamp_str}.json"
            filepath = os.path.join(output_dir, filename)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(experiment_summary, f, indent=2)
            experiment_summary["saved_to"] = filepath
            logger.info("Saved determinism experiment results to %s", filepath)
        except Exception as e:
            logger.warning(
                "Could not save determinism results to disk: %s", e
            )

    return experiment_summary
