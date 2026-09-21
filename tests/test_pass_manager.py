"""Tests for optimizer/pass_manager.py's graceful failure handling.

Covers: a pass that raises is skipped (not propagated), the rest of the
sequence still runs, an unknown pass ID is skipped the same way, and the
manager exposes which passes actually ran vs. were skipped via
`.executed` / `.failed` so callers (e.g. main.py) can report on it.

Also covers `run_with_states()`: per-pass before/after circuit snapshots
for normal, failing, and empty sequences, and that it leaves `run()`'s
own behavior untouched.

Run directly: `python tests/test_pass_manager.py`
Also discoverable by pytest, if installed: `pytest tests/`
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qiskit.circuit import QuantumCircuit

from optimizer.pass_manager import PassManager


def _add_x(circuit):
    circuit.x(0)
    return circuit


def _always_fails(circuit):
    raise RuntimeError("simulated pass failure")


def test_failing_pass_is_skipped_and_sequence_continues():
    registry = {"OK1": _add_x, "BROKEN": _always_fails, "OK2": _add_x}
    manager = PassManager(registry)

    result = manager.run(QuantumCircuit(1), ["OK1", "BROKEN", "OK2"])

    assert dict(result.count_ops()) == {"x": 2}
    assert manager.executed == ["OK1", "OK2"]
    assert len(manager.failed) == 1
    assert manager.failed[0][0] == "BROKEN"


def test_unknown_pass_id_is_skipped_not_raised():
    registry = {"OK1": _add_x}
    manager = PassManager(registry)

    result = manager.run(QuantumCircuit(1), ["OK1", "DOES_NOT_EXIST"])

    assert dict(result.count_ops()) == {"x": 1}
    assert manager.executed == ["OK1"]
    assert manager.failed[0][0] == "DOES_NOT_EXIST"


def test_all_passes_failing_returns_unmodified_circuit():
    registry = {"BROKEN": _always_fails}
    manager = PassManager(registry)
    circuit = QuantumCircuit(1)
    circuit.h(0)

    result = manager.run(circuit, ["BROKEN"])

    assert dict(result.count_ops()) == {"h": 1}  # circuit unchanged
    assert result is circuit
    assert manager.executed == []
    assert manager.failed[0][0] == "BROKEN"


def test_state_resets_between_runs():
    registry = {"OK1": _add_x, "BROKEN": _always_fails}
    manager = PassManager(registry)

    manager.run(QuantumCircuit(1), ["BROKEN"])
    assert manager.failed

    manager.run(QuantumCircuit(1), ["OK1"])
    assert manager.failed == []
    assert manager.executed == ["OK1"]


def test_run_with_states_normal_sequence_captures_before_after():
    registry = {"OK1": _add_x, "OK2": _add_x}
    manager = PassManager(registry)

    steps = manager.run_with_states(QuantumCircuit(1), ["OK1", "OK2"])

    assert [step["pass_id"] for step in steps] == ["OK1", "OK2"]
    assert all(step["succeeded"] for step in steps)

    assert dict(steps[0]["before"].count_ops()) == {}
    assert dict(steps[0]["after"].count_ops()) == {"x": 1}
    assert dict(steps[1]["before"].count_ops()) == {"x": 1}
    assert dict(steps[1]["after"].count_ops()) == {"x": 2}

    # before/after snapshots must be independent copies, not aliases that
    # later passes mutate out from under earlier steps.
    assert steps[0]["before"] is not steps[0]["after"]
    assert dict(steps[0]["before"].count_ops()) == {}


def test_run_with_states_failing_pass_reports_unchanged_state():
    registry = {"OK1": _add_x, "BROKEN": _always_fails, "OK2": _add_x}
    manager = PassManager(registry)

    steps = manager.run_with_states(QuantumCircuit(1), ["OK1", "BROKEN", "OK2"])

    assert [step["pass_id"] for step in steps] == ["OK1", "BROKEN", "OK2"]
    assert [step["succeeded"] for step in steps] == [True, False, True]

    broken_step = steps[1]
    assert dict(broken_step["before"].count_ops()) == dict(broken_step["after"].count_ops())
    assert broken_step["before"] is not broken_step["after"]

    assert manager.executed == ["OK1", "OK2"]
    assert manager.failed[0][0] == "BROKEN"


def test_run_with_states_unknown_pass_id_reports_unchanged_state():
    registry = {"OK1": _add_x}
    manager = PassManager(registry)

    steps = manager.run_with_states(QuantumCircuit(1), ["OK1", "DOES_NOT_EXIST"])

    unknown_step = steps[1]
    assert unknown_step["pass_id"] == "DOES_NOT_EXIST"
    assert unknown_step["succeeded"] is False
    assert dict(unknown_step["before"].count_ops()) == dict(unknown_step["after"].count_ops())


def test_run_with_states_empty_sequence_returns_empty_list():
    manager = PassManager({"OK1": _add_x})

    steps = manager.run_with_states(QuantumCircuit(1), [])

    assert steps == []
    assert manager.executed == []
    assert manager.failed == []


def test_run_is_unaffected_by_run_with_states_addition():
    registry = {"OK1": _add_x}
    manager = PassManager(registry)

    result = manager.run(QuantumCircuit(1), ["OK1"])

    assert dict(result.count_ops()) == {"x": 1}
    assert manager.executed == ["OK1"]


def _run_manually():
    test_failing_pass_is_skipped_and_sequence_continues()
    test_unknown_pass_id_is_skipped_not_raised()
    test_all_passes_failing_returns_unmodified_circuit()
    test_state_resets_between_runs()
    test_run_with_states_normal_sequence_captures_before_after()
    test_run_with_states_failing_pass_reports_unchanged_state()
    test_run_with_states_unknown_pass_id_reports_unchanged_state()
    test_run_with_states_empty_sequence_returns_empty_list()
    test_run_is_unaffected_by_run_with_states_addition()
    print("All pass-manager failure-handling tests passed.")


if __name__ == "__main__":
    _run_manually()
