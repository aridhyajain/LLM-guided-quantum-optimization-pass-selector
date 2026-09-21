"""Main entry point for the LLM-guided quantum pass selector.

Orchestrates the full pipeline described in docs/architecture.md:
    parse (parser.load_qasm)
    -> extract features (analyzer.feature_extractor.extract_features)
    -> build prompt + call LLM (llm.client.select_passes)
    -> validate the LLM's sequence (llm.validator.validate_sequence)
    -> run the validated sequence (optimizer.pass_manager.PassManager)
    -> equivalence check (optimizer.equivalence.check_pipeline_equivalence)
    -> metrics + baseline comparison (evaluation.baseline/metrics)

This file only orchestrates; it contains no pass logic, prompt logic, or
metric logic of its own -- each step delegates to the module that owns it.
"""

import json
import sys
from pathlib import Path

from analyzer.feature_extractor import extract_features
from evaluation.baseline import FIXED_SEQUENCE
from evaluation.metrics import circuit_metrics
from llm.client import select_passes
from llm.validator import validate_sequence
from optimizer.equivalence import EquivalenceCheckError, check_pipeline_equivalence
from optimizer.pass_manager import PassManager
from parser import load_qasm
from passes import pass_registry

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "input"
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_CIRCUIT = INPUT_DIR / "example.qasm"


def _safe_equivalence(original, optimized):
    """Wrap check_pipeline_equivalence so a non-unitary circuit (out of
    this project's current scope) can't crash the whole pipeline run."""
    try:
        return check_pipeline_equivalence(original, optimized)
    except EquivalenceCheckError as exc:
        print(f"  (equivalence check unavailable: {exc})")
        return None


def run_pipeline(qasm_path: Path, save: bool = True) -> dict:
    """Run one circuit through the full pipeline and return a result summary.

    Args:
        qasm_path: path to an OpenQASM 2.0 file.
        save: if True, write the result summary as JSON under results/.

    Returns:
        dict with the LLM's chosen sequence/source, per-arm metrics
        (original/llm/baseline), and equivalence verdicts.
    """
    qasm_path = Path(qasm_path)
    circuit_id = qasm_path.stem

    original = load_qasm(qasm_path)
    features = extract_features(original)

    llm_result = select_passes(features, circuit_id=circuit_id)
    sequence = llm_result.get("sequence", [])
    reasoning = llm_result.get("reasoning", {})
    source = llm_result.get("source", "unknown")

    is_valid, validation_message = validate_sequence(sequence)
    if not is_valid:
        print(
            f"LLM sequence failed validation ({validation_message}); "
            "falling back to the fixed baseline order."
        )
        sequence = list(FIXED_SEQUENCE)
        source = "baseline_fallback"

    manager = PassManager(pass_registry)

    llm_optimized = manager.run(load_qasm(qasm_path), sequence)
    llm_skipped = list(manager.failed)

    baseline_optimized = manager.run(load_qasm(qasm_path), FIXED_SEQUENCE)
    baseline_skipped = list(manager.failed)

    llm_equivalent = _safe_equivalence(original, llm_optimized)
    baseline_equivalent = _safe_equivalence(original, baseline_optimized)

    original_metrics = circuit_metrics(original)
    llm_metrics = circuit_metrics(llm_optimized)
    baseline_metrics = circuit_metrics(baseline_optimized)

    print(f"Circuit: {qasm_path.name}")
    print(f"Features: {features}")
    print(f"LLM-selected sequence ({source}): {sequence}")
    for pass_id in sequence:
        if pass_id in reasoning:
            print(f"  {pass_id}: {reasoning[pass_id]}")
    if llm_skipped:
        print(f"  Passes skipped due to errors: {llm_skipped}")
    print()
    print("Comparison against fixed baseline:")
    print(f"  original            : {original_metrics}")
    print(f"  LLM sequence        : {llm_metrics}  (equivalent={llm_equivalent})")
    print(
        f"  fixed baseline      : {baseline_metrics}  (equivalent={baseline_equivalent})"
    )

    result = {
        "circuit_id": circuit_id,
        "circuit_path": str(qasm_path),
        "features": features,
        "llm_sequence": sequence,
        "llm_reasoning": reasoning,
        "llm_source": source,
        "llm_skipped_passes": llm_skipped,
        "baseline_sequence": list(FIXED_SEQUENCE),
        "baseline_skipped_passes": baseline_skipped,
        "original_metrics": original_metrics,
        "llm_metrics": llm_metrics,
        "baseline_metrics": baseline_metrics,
        "llm_equivalent_to_original": llm_equivalent,
        "baseline_equivalent_to_original": baseline_equivalent,
    }

    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RESULTS_DIR / f"{circuit_id}_comparison.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved comparison to {out_path}")

    return result


def main():
    qasm_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CIRCUIT
    run_pipeline(qasm_path)


if __name__ == "__main__":
    main()
