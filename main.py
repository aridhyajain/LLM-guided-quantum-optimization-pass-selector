"""Main entry point for the LLM-guided quantum pass selector.

Orchestrates the full pipeline described in docs/architecture.md:
    parse (parser.load_qasm)
    -> extract features (analyzer.feature_extractor.extract_features)
    -> build prompt + call LLM (llm.client.select_passes)
    -> validate the LLM's sequence (llm.validator.validate_sequence)
    -> run the validated sequence with per-pass states
       (optimizer.pass_manager.PassManager.run_with_states)
    -> equivalence check (optimizer.equivalence.check_pipeline_equivalence)
    -> metrics + baseline comparison (evaluation.baseline/metrics)
    -> explanation-consistency scoring (evaluation.explanation_consistency)

This file only orchestrates; it contains no pass logic, prompt logic, or
metric logic of its own -- each step delegates to the module that owns it.
"""

import json
import sys
from pathlib import Path

from analyzer.feature_extractor import extract_features
from evaluation.baseline import FIXED_SEQUENCE
from evaluation.explanation_consistency import verify_explanations
from evaluation.metrics import circuit_metrics
from llm.client import BASELINE_REASONING, select_passes
from llm.validator import validate_sequence
from optimizer.equivalence import EquivalenceCheckError, check_pipeline_equivalence
from optimizer.pass_manager import PassManager
from parser import load_qasm
from passes import pass_registry

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "input"
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_CIRCUIT = INPUT_DIR / "example.qasm"

# Reasoning is canned text on a baseline-fallback run (no real LLM output
# exists to check), so the LLM arm's explanation consistency is left
# unscored rather than graded against text it didn't actually produce.
LLM_NOT_SCORED_REASON = "not scored: baseline fallback, no LLM explanation"

# BASELINE_REASONING (llm/client.py) names each pass directly in its text
# (e.g. "Baseline fallback: Inverse Gate Cancellation"), so
# verify_explanations()'s keyword-match check passes almost for free here.
# The baseline arm is still scored (for a reference number), but it is a
# canned-reasoning control, not a fair comparison to the LLM arm's
# free-text reasoning -- callers should not treat the two scores as
# apples-to-apples.
BASELINE_EXPLANATION_NOTE = (
    "canned-reasoning control: BASELINE_REASONING text names each pass "
    "directly, so keyword-match credit is close to automatic -- not a "
    "fair comparison to the LLM arm's free-text reasoning."
)


def _final_circuit(input_circuit, states):
    """Derive the final circuit from run_with_states() output.

    run_with_states() returns per-pass before/after snapshots rather than
    the final circuit directly. The final circuit is the "after" of the
    last step (a failed step's "after" is just a copy of its "before", so
    this is safe even if the last pass in the sequence failed). An empty
    sequence produces no steps, so the final circuit is the input circuit
    unchanged.
    """
    if not states:
        return input_circuit
    return states[-1]["after"]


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

    llm_states = manager.run_with_states(load_qasm(qasm_path), sequence)
    llm_optimized = _final_circuit(original, llm_states)
    llm_skipped = list(manager.failed)

    baseline_states = manager.run_with_states(load_qasm(qasm_path), FIXED_SEQUENCE)
    baseline_optimized = _final_circuit(original, baseline_states)
    baseline_skipped = list(manager.failed)

    llm_equivalent = _safe_equivalence(original, llm_optimized)
    baseline_equivalent = _safe_equivalence(original, baseline_optimized)

    original_metrics = circuit_metrics(original)
    llm_metrics = circuit_metrics(llm_optimized)
    baseline_metrics = circuit_metrics(baseline_optimized)

    if source == "baseline_fallback":
        # Canned BASELINE_REASONING text, not something the LLM actually
        # produced -- scoring it as "the LLM's explanation" would be
        # meaningless, so mark it unscored instead.
        llm_explanation_consistency = {
            "score": None,
            "reason": LLM_NOT_SCORED_REASON,
            "results": {},
        }
    else:
        llm_explanation_consistency = verify_explanations(sequence, reasoning, llm_states)

    # BASELINE_REASONING's keys match FIXED_SEQUENCE exactly (both are the
    # deterministic [P1..P6] order), so the fixed-baseline arm can still be
    # run through the same verify_explanations() machinery -- but see
    # BASELINE_EXPLANATION_NOTE: it's a canned-reasoning control, not a
    # fair comparison to the LLM arm.
    baseline_explanation_consistency = verify_explanations(
        FIXED_SEQUENCE, BASELINE_REASONING, baseline_states
    )
    baseline_explanation_consistency["note"] = BASELINE_EXPLANATION_NOTE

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
    print()
    print("Explanation consistency (does the LLM's stated reason for a pass")
    print("match what that pass measurably did?):")
    if llm_explanation_consistency["score"] is None:
        print(f"  LLM sequence   : {llm_explanation_consistency['reason']}")
    else:
        print(f"  LLM sequence   : score={llm_explanation_consistency['score']:.2f}")
        for pass_id, pass_result in llm_explanation_consistency["results"].items():
            print(
                f"    {pass_id}: consistent={pass_result.get('consistent')} "
                f"state={pass_result.get('state')}"
            )
    print(
        f"  fixed baseline : score={baseline_explanation_consistency['score']:.2f} "
        "(canned-reasoning control, not a fair comparison -- see note in saved JSON)"
    )
    for pass_id, pass_result in baseline_explanation_consistency["results"].items():
        print(
            f"    {pass_id}: consistent={pass_result.get('consistent')} "
            f"state={pass_result.get('state')}"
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
        "llm_explanation_consistency": llm_explanation_consistency,
        "baseline_explanation_consistency": baseline_explanation_consistency,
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
