"""Tests for webapp/view_model.py's pure dict -> table-data helpers.

Uses real result shapes from webapp/tests/fixtures/ (results/*.json is
gitignored, so the fixtures are tracked copies):
    - comparison_llm.json: a real results/redundant_12q_comparison.json
      (genuine LLM run).
    - comparison_fallback.json: main.run_pipeline()'s real output on
      input/example.qasm with select_passes mocked to return the baseline
      fallback (LLM arm score is None).
    - determinism_with_fallback.json: a real results/determinism_*.json
      whose run 1 is a baseline_fallback.

No Streamlit, no pipeline, and no network access.

Run: `python -m pytest webapp/tests -q`
"""

import json
import unittest
from pathlib import Path

from webapp import view_model as vm

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load(name):
    with open(FIXTURES / name, encoding="utf-8") as f:
        return json.load(f)


class TestClassifyResult(unittest.TestCase):
    def test_comparison_and_determinism_files_are_told_apart(self):
        self.assertEqual(vm.classify_result(_load("comparison_llm.json")), "comparison")
        self.assertEqual(
            vm.classify_result(_load("comparison_fallback.json")), "comparison"
        )
        self.assertEqual(
            vm.classify_result(_load("determinism_with_fallback.json")),
            "determinism",
        )

    def test_unrecognised_json_is_unknown(self):
        self.assertEqual(vm.classify_result({"total_attempts": 3}), "unknown")
        self.assertEqual(vm.classify_result([1, 2]), "unknown")
        self.assertEqual(vm.classify_result(None), "unknown")


class TestFormatting(unittest.TestCase):
    def test_none_score_is_not_scored_never_zero(self):
        self.assertEqual(vm.format_score(None), "not scored")
        self.assertEqual(vm.format_score(0.0), "0.00")
        self.assertEqual(vm.format_score(1.0), "1.00")
        self.assertEqual(vm.format_score(0.5), "0.50")

    def test_equivalence_label_keeps_none_distinct_from_false(self):
        self.assertEqual(vm.equivalence_label(True), "equivalent")
        self.assertEqual(vm.equivalence_label(False), "NOT equivalent")
        self.assertEqual(vm.equivalence_label(None), "not checked")

    def test_format_sequence(self):
        self.assertEqual(vm.format_sequence(["P2", "P3"]), "P2 -> P3")
        self.assertEqual(vm.format_sequence([]), "(empty)")
        self.assertEqual(vm.format_sequence(None), "(empty)")

    def test_format_elapsed(self):
        self.assertEqual(vm.format_elapsed(0.4), "0 s")
        self.assertEqual(vm.format_elapsed(42.9), "42 s")
        self.assertEqual(vm.format_elapsed(65), "1 min 05 s")
        self.assertEqual(vm.format_elapsed(150), "2 min 30 s")


class TestNormalLlmRun(unittest.TestCase):
    def setUp(self):
        self.result = _load("comparison_llm.json")

    def test_is_not_a_fallback(self):
        self.assertFalse(vm.is_fallback(self.result))

    def test_metrics_rows_show_all_three_arms_with_equivalence(self):
        self.assertEqual(
            vm.metrics_rows(self.result),
            [
                {
                    "arm": "original",
                    "gate_count": 137,
                    "depth": 42,
                    "cnot_count": 26,
                    "equivalent_to_original": "(reference)",
                },
                {
                    "arm": "LLM sequence",
                    "gate_count": 49,
                    "depth": 34,
                    "cnot_count": 26,
                    "equivalent_to_original": "equivalent",
                },
                {
                    "arm": "fixed baseline",
                    "gate_count": 45,
                    "depth": 34,
                    "cnot_count": 22,
                    "equivalent_to_original": "equivalent",
                },
            ],
        )

    def test_sequence_rows_pair_each_pass_with_its_reasoning(self):
        rows = vm.sequence_rows(
            self.result["llm_sequence"], self.result["llm_reasoning"]
        )

        self.assertEqual([row["step"] for row in rows], [1, 2])
        self.assertEqual([row["pass"] for row in rows], ["P2", "P3"])
        self.assertEqual(rows[0]["reasoning"], self.result["llm_reasoning"]["P2"])
        self.assertEqual(rows[1]["reasoning"], self.result["llm_reasoning"]["P3"])

    def test_sequence_rows_without_reasoning_leave_it_blank(self):
        rows = vm.sequence_rows(self.result["baseline_sequence"])

        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row["reasoning"] == "" for row in rows))

    def test_llm_score_is_shown(self):
        self.assertEqual(
            vm.llm_score_summary(self.result),
            {"scored": True, "label": "1.00", "reason": ""},
        )

    def test_baseline_score_carries_the_canned_reasoning_note(self):
        summary = vm.baseline_score_summary(self.result)

        self.assertEqual(summary["label"], "0.00")
        self.assertEqual(
            summary["note"], self.result["baseline_explanation_consistency"]["note"]
        )
        self.assertIn("canned-reasoning control", summary["note"])

    def test_llm_consistency_rows(self):
        rows = vm.consistency_rows(self.result["llm_explanation_consistency"])

        self.assertEqual(
            rows,
            [
                {
                    "pass": "P2",
                    "state": "CONSISTENT",
                    "specific_via": "both",
                    "claimed_metrics": "none",
                    "gate_count": "decreased (137 -> 89)",
                    "depth": "not tracked",
                    "cnot_count": "no decrease (26 -> 26)",
                },
                {
                    "pass": "P3",
                    "state": "CONSISTENT",
                    "specific_via": "feature_reference",
                    "claimed_metrics": "none",
                    "gate_count": "decreased (89 -> 49)",
                    "depth": "not tracked",
                    "cnot_count": "not tracked",
                },
            ],
        )

    def test_baseline_consistency_rows_cover_every_state_in_the_file(self):
        rows = vm.consistency_rows(self.result["baseline_explanation_consistency"])

        self.assertEqual([row["pass"] for row in rows], ["P1", "P2", "P3", "P4", "P5", "P6"])
        self.assertEqual(
            [row["state"] for row in rows],
            ["UNEXPLAINED_EFFECT"] * 4 + ["CONTRADICTED"] * 2,
        )
        # specific_via is null in the JSON for every baseline pass.
        self.assertTrue(all(row["specific_via"] == "none" for row in rows))
        # P4 tracks gate_count and depth; P5 tracks depth only.
        self.assertEqual(rows[3]["gate_count"], "decreased (49 -> 45)")
        self.assertEqual(rows[3]["depth"], "no decrease (34 -> 34)")
        self.assertEqual(rows[3]["cnot_count"], "not tracked")
        self.assertEqual(rows[4]["depth"], "no decrease (34 -> 34)")
        self.assertEqual(rows[4]["gate_count"], "not tracked")


class TestConsistencyRowEdgeCases(unittest.TestCase):
    """Per-pass result shapes verify_explanations() can also emit."""

    def test_claimed_metrics_are_listed(self):
        rows = vm.consistency_rows(
            {
                "results": {
                    "P2": {
                        "pass_id": "P2",
                        "consistent": False,
                        "state": "NO_OP",
                        "specific_via": "feature_reference",
                        "claimed_metrics": ["cnot_count"],
                        "metric_results": {"gate_count": True, "cnot_count": False},
                        "before_metrics": {"gate_count": 7, "depth": 5, "cnot_count": 1},
                        "after_metrics": {"gate_count": 3, "depth": 3, "cnot_count": 1},
                    }
                },
                "score": 0.0,
            }
        )

        self.assertEqual(rows[0]["state"], "NO_OP")
        self.assertEqual(rows[0]["claimed_metrics"], "cnot_count")

    def test_results_without_state_or_metrics_show_their_reason(self):
        rows = vm.consistency_rows(
            {
                "results": {
                    "P1": {
                        "pass_id": "P1",
                        "consistent": False,
                        "reason": "No execution state found for this pass.",
                    },
                    "P9": {
                        "pass_id": "P9",
                        "consistent": False,
                        "state": "UNKNOWN_PASS",
                        "reason": "Unknown pass ID.",
                    },
                },
                "score": 0.0,
            }
        )

        self.assertEqual(rows[0]["state"], "(none)")
        self.assertEqual(rows[0]["reason"], "No execution state found for this pass.")
        self.assertEqual(rows[0]["gate_count"], "not tracked")
        self.assertEqual(rows[1]["state"], "UNKNOWN_PASS")
        self.assertEqual(rows[1]["reason"], "Unknown pass ID.")

    def test_empty_or_missing_consistency_gives_no_rows(self):
        self.assertEqual(vm.consistency_rows({"results": {}, "score": None}), [])
        self.assertEqual(vm.consistency_rows({}), [])
        self.assertEqual(vm.consistency_rows(None), [])


class TestBaselineFallbackRun(unittest.TestCase):
    def setUp(self):
        self.result = _load("comparison_fallback.json")

    def test_fixture_is_the_unscored_shape(self):
        self.assertEqual(self.result["llm_source"], "baseline_fallback")
        self.assertIsNone(self.result["llm_explanation_consistency"]["score"])

    def test_is_a_fallback(self):
        self.assertTrue(vm.is_fallback(self.result))

    def test_llm_arm_is_not_scored_and_never_zero(self):
        summary = vm.llm_score_summary(self.result)

        self.assertFalse(summary["scored"])
        self.assertEqual(summary["label"], "not scored")
        self.assertNotIn("0", summary["label"])
        self.assertEqual(
            summary["reason"], self.result["llm_explanation_consistency"]["reason"]
        )

    def test_fallback_is_not_scored_even_if_an_old_file_has_a_number(self):
        self.result["llm_explanation_consistency"] = {"results": {}, "score": 0.5}

        summary = vm.llm_score_summary(self.result)

        self.assertFalse(summary["scored"])
        self.assertEqual(summary["label"], "not scored")

    def test_llm_arm_has_no_consistency_rows(self):
        self.assertEqual(
            vm.consistency_rows(self.result["llm_explanation_consistency"]), []
        )

    def test_metrics_rows_mark_the_llm_arm_as_fallback(self):
        rows = vm.metrics_rows(self.result)

        self.assertEqual(
            [row["arm"] for row in rows],
            ["original", "LLM sequence (baseline fallback)", "fixed baseline"],
        )
        self.assertEqual(rows[1]["gate_count"], self.result["llm_metrics"]["gate_count"])

    def test_baseline_arm_is_still_scored_and_labelled(self):
        summary = vm.baseline_score_summary(self.result)

        self.assertEqual(
            summary["label"],
            f"{self.result['baseline_explanation_consistency']['score']:.2f}",
        )
        self.assertIn("canned-reasoning control", summary["note"])


class TestMissingAndPartialFields(unittest.TestCase):
    def test_unavailable_equivalence_check_is_not_reported_as_a_failure(self):
        result = _load("comparison_llm.json")
        result["llm_equivalent_to_original"] = None
        result["baseline_equivalent_to_original"] = False

        rows = vm.metrics_rows(result)

        self.assertEqual(rows[1]["equivalent_to_original"], "not checked")
        self.assertEqual(rows[2]["equivalent_to_original"], "NOT equivalent")

    def test_empty_dict_does_not_crash_any_comparison_helper(self):
        self.assertEqual(len(vm.metrics_rows({})), 3)
        self.assertIsNone(vm.metrics_rows({})[0]["gate_count"])
        self.assertEqual(vm.llm_score_summary({})["label"], "not scored")
        self.assertEqual(
            vm.baseline_score_summary({}), {"label": "not scored", "note": ""}
        )
        self.assertEqual(vm.sequence_rows(None), [])
        self.assertEqual(vm.skipped_rows(None), [])

    def test_skipped_rows_accept_live_tuples_and_saved_lists(self):
        self.assertEqual(
            vm.skipped_rows([("P4", "boom"), ["P5", "bang"]]),
            [{"pass": "P4", "error": "boom"}, {"pass": "P5", "error": "bang"}],
        )
        self.assertEqual(vm.skipped_rows(["P6"]), [{"pass": "P6", "error": ""}])


class TestDeterminismFileWithFallbackRun(unittest.TestCase):
    def setUp(self):
        self.data = _load("determinism_with_fallback.json")

    def test_fallback_run_is_identified(self):
        self.assertEqual(vm.fallback_run_indexes(self.data), [1])

    def test_run_rows_show_each_source_and_flag_only_the_fallback(self):
        rows = vm.determinism_run_rows(self.data)

        self.assertEqual([row["run"] for row in rows], [1, 2, 3, 4, 5])
        self.assertEqual(
            [row["source"] for row in rows],
            ["baseline_fallback", "llm", "llm", "llm", "llm"],
        )
        self.assertIn("FALLBACK", rows[0]["flag"])
        self.assertTrue(all(row["flag"] == "" for row in rows[1:]))
        self.assertEqual(rows[0]["sequence"], "P1 -> P2 -> P3 -> P4 -> P5 -> P6")
        self.assertEqual(rows[1]["sequence"], "P2 -> P3")
        self.assertEqual([row["attempts"] for row in rows], [1, 2, 1, 1, 1])

    def test_metric_rows(self):
        self.assertEqual(
            vm.determinism_metric_rows(self.data),
            [
                {"metric": "number_of_runs", "value": "5"},
                {"metric": "number_of_unique_sequences", "value": "2"},
                {"metric": "most_common_sequence", "value": "P2 -> P3"},
                {"metric": "exact_match_rate", "value": "0.8"},
            ],
        )

    def test_sequence_count_rows_decode_the_json_encoded_keys(self):
        self.assertEqual(
            vm.determinism_sequence_count_rows(self.data),
            [
                {"sequence": "P2 -> P3", "runs": 4},
                {"sequence": "P1 -> P2 -> P3 -> P4 -> P5 -> P6", "runs": 1},
            ],
        )

    def test_meta_rows(self):
        self.assertEqual(
            vm.determinism_meta_rows(self.data),
            [
                {"field": "circuit_id", "value": "redundant_12q"},
                {"field": "model", "value": "gemini-3.5-flash-lite"},
                {"field": "temperature", "value": "0.0"},
                {"field": "timestamp", "value": "2026-10-13T17:59:33.627503+00:00"},
            ],
        )

    def test_clean_file_has_no_flagged_runs(self):
        for run in self.data["runs"]:
            run["source"] = "llm"

        self.assertEqual(vm.fallback_run_indexes(self.data), [])
        self.assertTrue(
            all(row["flag"] == "" for row in vm.determinism_run_rows(self.data))
        )

    def test_empty_determinism_dict_does_not_crash(self):
        self.assertEqual(vm.determinism_run_rows({}), [])
        self.assertEqual(vm.fallback_run_indexes({}), [])
        self.assertEqual(vm.determinism_sequence_count_rows({}), [])
        self.assertEqual(len(vm.determinism_metric_rows({})), 4)


if __name__ == "__main__":
    unittest.main()
