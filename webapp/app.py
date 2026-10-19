"""Localhost-only Streamlit viewer for the pass-selector pipeline.

Optional and NOT part of the pipeline: a thin layer that calls
main.run_pipeline() and renders the dict it returns, or renders a saved
results/*.json file. It contains no pipeline, pass, prompt, scoring, or
metric logic of its own -- table shaping lives in webapp/view_model.py
and background-run bookkeeping in webapp/runner.py.

Start it from the project root with:
    python -m webapp
"""

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Streamlit puts this file's folder on sys.path, not the project root.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from webapp import style
from webapp import view_model as vm
from webapp.runner import PipelineRunner

INPUT_DIR = PROJECT_ROOT / "input"
RESULTS_DIR = PROJECT_ROOT / "results"

LOCAL_ADDRESSES = ("localhost", "127.0.0.1", "::1")

STATE_LEGEND = (
    "state: CONSISTENT = specific explanation and a measurable effect; "
    "NO_OP = specific explanation, no measurable effect; "
    "UNEXPLAINED_EFFECT = measurable effect, no specific explanation; "
    "CONTRADICTED = neither. Metric columns come from metric_results "
    "(with before -> after values); \"not tracked\" means the metric is "
    "not one that pass is checked against."
)


def _require_localhost():
    """Refuse to render unless the server is bound to a loopback address.

    Streamlit listens on every network interface when server.address is
    unset, so a bare `streamlit run webapp/app.py` is stopped here.
    """
    if st.get_option("server.address") not in LOCAL_ADDRESSES:
        st.error(
            "This app only runs bound to localhost. Stop it and start it "
            "from the project root with `python -m webapp`."
        )
        st.stop()


def _run_pipeline(qasm_path):
    # Imported here, on the worker thread, so that viewing History never
    # loads the pipeline or LLM modules at all.
    from main import run_pipeline

    return run_pipeline(qasm_path, save=False)


@st.cache_resource
def _get_runner():
    """One runner per server process, so reruns and extra browser tabs
    all see (and are blocked by) the same in-progress run."""
    return PipelineRunner(_run_pipeline)


def _table(rows):
    if rows:
        st.table(rows, hide_index=True)
    else:
        st.caption("(nothing to show)")


def render_comparison(result):
    """Results view for a run_pipeline() dict / *_comparison.json file."""
    fallback = vm.is_fallback(result)
    llm_score = vm.llm_score_summary(result)
    baseline_score = vm.baseline_score_summary(result)

    st.subheader(f"Circuit: {result.get('circuit_id', '(unknown)')}")

    if fallback:
        st.error(
            "**BASELINE FALLBACK - this is not an LLM result.** "
            "`llm_source` is `baseline_fallback`: the LLM call failed or "
            "its sequence was rejected, so the \"LLM sequence\" arm below "
            "is the fixed baseline order and its explanation consistency "
            "is not scored."
        )

    st.markdown("#### Metrics")
    _table(vm.metrics_rows(result))

    st.markdown("#### LLM-selected sequence")
    st.caption(f"llm_source: {result.get('llm_source', '(missing)')}")
    _table(vm.sequence_rows(result.get("llm_sequence"), result.get("llm_reasoning")))
    llm_skipped = vm.skipped_rows(result.get("llm_skipped_passes"))
    if llm_skipped:
        st.warning("Passes skipped due to errors in the LLM arm:")
        _table(llm_skipped)

    st.markdown("#### Explanation consistency")
    llm_column, baseline_column = st.columns(2)
    llm_column.metric("LLM arm score", llm_score["label"])
    if llm_score["reason"]:
        llm_column.caption(llm_score["reason"])
    baseline_column.metric(
        "Fixed-baseline arm score (canned-reasoning control)",
        baseline_score["label"],
    )
    if baseline_score["note"]:
        baseline_column.caption(baseline_score["note"])

    if llm_score["scored"]:
        _table(vm.consistency_rows(result.get("llm_explanation_consistency")))
        st.caption(STATE_LEGEND)
    else:
        st.info("LLM arm: not scored, so there is no per-pass table for it.")

    with st.expander("Fixed-baseline arm per pass (canned-reasoning control)"):
        if baseline_score["note"]:
            st.caption(baseline_score["note"])
        st.write(
            "baseline_sequence: "
            + vm.format_sequence(result.get("baseline_sequence"))
        )
        _table(vm.consistency_rows(result.get("baseline_explanation_consistency")))
        baseline_skipped = vm.skipped_rows(result.get("baseline_skipped_passes"))
        if baseline_skipped:
            st.warning("Passes skipped due to errors in the baseline arm:")
            _table(baseline_skipped)

    with st.expander("Circuit features"):
        st.json(result.get("features", {}))


def render_determinism(data):
    """Results view for a results/determinism_*.json file."""
    st.subheader(f"Determinism: {data.get('circuit_id', '(unknown)')}")

    runs = data.get("runs") or []
    fallback_runs = vm.fallback_run_indexes(data)
    if fallback_runs:
        listed = ", ".join(str(index) for index in fallback_runs)
        st.error(
            f"**NOT A CLEAN RESULT - {len(fallback_runs)} of {len(runs)} "
            f"run(s) are `baseline_fallback` (run {listed}).** Those runs "
            "returned the fixed baseline order, not an LLM answer, and the "
            "metrics below still count them."
        )

    settings_column, metrics_column = st.columns(2)
    with settings_column:
        st.markdown("#### Experiment")
        _table(vm.determinism_meta_rows(data))
    with metrics_column:
        st.markdown("#### Metrics")
        _table(vm.determinism_metric_rows(data))

    st.markdown("#### Sequence counts")
    _table(vm.determinism_sequence_count_rows(data))

    st.markdown("#### Runs")
    _table(vm.determinism_run_rows(data))

    with st.expander("Reasoning per run"):
        for run in runs:
            st.markdown(
                f"**Run {run.get('run_index')}** - source: {run.get('source')}"
            )
            _table(vm.sequence_rows(run.get("sequence"), run.get("reasoning")))

    with st.expander("Circuit features"):
        st.json(data.get("features", {}))


def render_run_tab():
    runner = _get_runner()

    circuits = sorted(INPUT_DIR.glob("*.qasm"))
    if not circuits:
        st.info("No .qasm files found in input/.")
        return

    job = runner.snapshot()
    running = job is not None and job["status"] == "running"

    circuit = st.selectbox(
        "Circuit (input/*.qasm)",
        circuits,
        format_func=lambda path: path.name,
        disabled=running,
    )
    if st.button("Run pipeline", type="primary", disabled=running):
        # start() does nothing if a run is already active, so a second
        # click that lands before the button greys out can't start another.
        runner.start(circuit)
        st.rerun()

    @st.fragment(run_every=1.0 if running else None)
    def _run_status():
        current = runner.snapshot()
        if current is not None and current["status"] == "running":
            st.status(
                f"Running the pipeline on {current['circuit']} - "
                f"{vm.format_elapsed(current['elapsed_seconds'])} elapsed "
                "(a run usually takes 30 s to 2.5 min). The History tab "
                "stays usable meanwhile.",
                state="running",
            )
        elif running:
            # The run ended since the last full render: redraw the whole
            # page to re-enable the controls and show the outcome.
            st.rerun()

    _run_status()

    if job is None:
        st.caption("Pick a circuit and click Run pipeline. Results are not saved to results/.")
    elif job["status"] == "error":
        st.error(f"Run on {job['circuit']} failed - {job['error']}")
    elif job["status"] == "done":
        st.caption(
            f"Finished {job['circuit']} in "
            f"{vm.format_elapsed(job['elapsed_seconds'])} (not saved to results/)."
        )
        render_comparison(job["result"])


def render_history_tab():
    st.caption("Reads saved files from results/ only. This tab makes no API calls.")

    files = sorted(
        {
            *RESULTS_DIR.glob("*comparison.json"),
            *RESULTS_DIR.glob("determinism*.json"),
        }
    )
    if not files:
        st.info("No *comparison.json or determinism*.json files found in results/.")
        return

    chosen = st.selectbox("Result file", files, format_func=lambda path: path.name)

    try:
        with open(chosen, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        st.error(f"Could not read {chosen.name}: {exc}")
        return

    kind = vm.classify_result(data)
    if kind == "comparison":
        render_comparison(data)
    elif kind == "determinism":
        render_determinism(data)
    else:
        st.warning(
            f"{chosen.name} is neither a pipeline comparison nor a "
            "determinism result, so it can't be rendered here."
        )


def main():
    st.set_page_config(page_title="Quantum pass selector", layout="wide")
    _require_localhost()
    style.apply()

    st.title("LLM-guided quantum pass selector")
    st.caption("Local viewer over main.run_pipeline() - optional, not part of the pipeline.")

    run_tab, history_tab = st.tabs(["Run", "History"])
    with run_tab:
        render_run_tab()
    with history_tab:
        render_history_tab()


main()
