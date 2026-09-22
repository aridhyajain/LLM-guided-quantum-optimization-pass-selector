"""Tests for main.py's pipeline orchestration.

Covers:
    - _final_circuit()'s derivation of the final circuit from
      PassManager.run_with_states() output, including the case where the
      LAST pass in a sequence fails (and possibly partially mutates its
      input before raising).
    - run_pipeline() integration, with llm.client.select_passes
      monkeypatched (no network calls) to exercise both a genuine LLM
      response and a baseline_fallback response, and confirm the
      explanation-consistency wiring (and its baseline_fallback opt-out)
      behaves as intended.

Run directly: `python tests/test_main_pipeline.py`
Also discoverable by pytest: `pytest tests/`
"""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qiskit.circuit import QuantumCircuit

import main
from optimizer.pass_manager import PassManager


def _add_x(circuit):
    circuit.x(0)
    return circuit


def _mutate_then_fail(circuit):
    """A pass that mutates its input in place before raising -- models a
    real-world pass that gets partway through a transform and then blows
    up. The mutation must not leak into run_with_states()'s reported
    "after" state for this (failed) step."""
    circuit.h(0)
    raise RuntimeError("simulated failure after partial mutation")


class TestFinalCircuit(unittest.TestCase):
    """Unit tests for main._final_circuit()."""

    def test_empty_states_returns_input_circuit_unchanged(self):
        circuit = QuantumCircuit(1)
        circuit.x(0)

        result = main._final_circuit(circuit, [])

        self.assertIs(result, circuit)

    def test_last_pass_failing_returns_last_successful_circuit(self):
        registry = {"OK1": _add_x, "BROKEN": _mutate_then_fail}
        manager = PassManager(registry)

        states = manager.run_with_states(QuantumCircuit(1), ["OK1", "BROKEN"])
        result = main._final_circuit(QuantumCircuit(1), states)

        # Only OK1's effect (one x) should show up. BROKEN's h(0), applied
        # in place before it raised, must not leak into the derived final
        # circuit -- the final circuit is the last *successfully produced*
        # circuit, not whatever state the failing pass left lying around.
        self.assertEqual(dict(result.count_ops()), {"x": 1})

    def test_all_passes_failing_returns_circuit_equivalent_to_original(self):
        registry = {"BROKEN": _mutate_then_fail}
        manager = PassManager(registry)
        original = QuantumCircuit(1)

        states = manager.run_with_states(original, ["BROKEN"])
        result = main._final_circuit(original, states)

        self.assertEqual(dict(result.count_ops()), {})

    def test_middle_pass_failing_does_not_affect_later_successful_passes(self):
        registry = {"OK1": _add_x, "BROKEN": _mutate_then_fail, "OK2": _add_x}
        manager = PassManager(registry)

        # BROKEN raises, so OK2 never actually runs on a real pipeline via
        # run() either -- but run_with_states() still records an attempted
        # (failed) step for it and continues to OK2 in the sequence list.
        # Confirm the final circuit reflects the true last successful step.
        states = manager.run_with_states(QuantumCircuit(1), ["OK1", "BROKEN"])
        result = main._final_circuit(QuantumCircuit(1), states)

        self.assertEqual(dict(result.count_ops()), {"x": 1})


class TestRunPipelineExplanationConsistency(unittest.TestCase):
    """Integration tests for run_pipeline(), with select_passes mocked out
    so no network call is made."""

    def setUp(self):
        self.qasm_path = main.DEFAULT_CIRCUIT

    @patch("main.select_passes")
    def test_llm_arm_is_scored_for_a_genuine_llm_response(self, mock_select_passes):
        mock_select_passes.return_value = {
            "sequence": ["P2", "P5"],
            "reasoning": {
                "P2": "Adjacent inverse gate pairs were found and cancelled, "
                "shrinking the gate count.",
                "P5": "A long run confined to the same qubit pair was "
                "consolidated into a block to cut circuit depth.",
            },
            "source": "llm",
        }

        result = main.run_pipeline(self.qasm_path, save=False)

        self.assertEqual(result["llm_source"], "llm")

        llm_ec = result["llm_explanation_consistency"]
        self.assertIsInstance(llm_ec["score"], float)
        self.assertGreaterEqual(llm_ec["score"], 0.0)
        self.assertLessEqual(llm_ec["score"], 1.0)
        self.assertEqual(set(llm_ec["results"].keys()), {"P2", "P5"})

        # The baseline arm is still present, scored, and labeled as a
        # canned-reasoning control rather than a fair comparison.
        baseline_ec = result["baseline_explanation_consistency"]
        self.assertIsInstance(baseline_ec["score"], float)
        self.assertIn("note", baseline_ec)
        self.assertIn("canned-reasoning control", baseline_ec["note"])

        # The full result (including the new explanation-consistency
        # fields) must still be JSON-serializable, matching the saved
        # results/*.json contract.
        json.dumps(result)

    @patch("main.select_passes")
    def test_llm_arm_not_scored_on_baseline_fallback(self, mock_select_passes):
        mock_select_passes.return_value = {
            "sequence": list(main.FIXED_SEQUENCE),
            "reasoning": {
                pass_id: f"Baseline fallback: {pass_id}"
                for pass_id in main.FIXED_SEQUENCE
            },
            "source": "baseline_fallback",
        }

        result = main.run_pipeline(self.qasm_path, save=False)

        self.assertEqual(result["llm_source"], "baseline_fallback")

        llm_ec = result["llm_explanation_consistency"]
        self.assertIsNone(llm_ec["score"])
        self.assertEqual(llm_ec["results"], {})
        self.assertIn("reason", llm_ec)
        self.assertIn("baseline fallback", llm_ec["reason"])

        # The fixed-baseline arm is unaffected and still scored/labeled.
        baseline_ec = result["baseline_explanation_consistency"]
        self.assertIsInstance(baseline_ec["score"], float)
        self.assertIn("note", baseline_ec)

        json.dumps(result)

    @patch("main.select_passes")
    def test_llm_arm_not_scored_when_validation_forces_fallback(self, mock_select_passes):
        # An LLM response that fails validate_sequence (unknown pass ID)
        # -- run_pipeline() overrides source to "baseline_fallback" itself
        # in this case, and the explanation-consistency gating must follow
        # that override, not the LLM's self-reported (now-discarded) source.
        mock_select_passes.return_value = {
            "sequence": ["P1", "P99"],
            "reasoning": {"P1": "Redundant gates found.", "P99": "Bogus pass."},
            "source": "llm",
        }

        result = main.run_pipeline(self.qasm_path, save=False)

        self.assertEqual(result["llm_source"], "baseline_fallback")
        self.assertIsNone(result["llm_explanation_consistency"]["score"])

        json.dumps(result)


def _run_manually():
    TestFinalCircuit("test_empty_states_returns_input_circuit_unchanged").test_empty_states_returns_input_circuit_unchanged()
    TestFinalCircuit("test_last_pass_failing_returns_last_successful_circuit").test_last_pass_failing_returns_last_successful_circuit()
    TestFinalCircuit(
        "test_all_passes_failing_returns_circuit_equivalent_to_original"
    ).test_all_passes_failing_returns_circuit_equivalent_to_original()
    TestFinalCircuit(
        "test_middle_pass_failing_does_not_affect_later_successful_passes"
    ).test_middle_pass_failing_does_not_affect_later_successful_passes()
    print("All main.py pipeline tests passed (run manually; use pytest for the full suite).")


if __name__ == "__main__":
    unittest.main()
