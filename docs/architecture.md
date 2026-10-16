# System Architecture

**Status:** Living document — this is the single source of truth for the project.
Update this file whenever a design decision changes, regardless of which tool
(Claude Code, Antigravity, Codex, or a fresh chat) made the change. Any AI
coding tool working on this repo should read this file first before writing code.

See `docs/reproducibility.md` for exact setup/versioning steps and this
project's non-determinism review (M1 scope: `passes/`, `optimizer/`,
`parser/`).

---

## Pipeline

1. OpenQASM 2.0 input (`input/`)
2. Parsing → Quantum IR
3. Circuit feature extraction (`analyzer/`)
4. LLM pass selection and ordering (`llm/`)
5. Pass-output validation (`llm/validator.py`)
6. Pass-manager execution (`optimizer/pass_manager.py`)
7. Optimized circuit output
8. Metrics collection and baseline comparison (`evaluation/`)
9. Explanation-consistency evaluation (`evaluation/metrics.py`)

## Key Design Decision: Parsing

**Decided (team-confirmed): Do NOT hand-roll a lexer/parser for OpenQASM.**
`lark` has been removed from `requirements.txt` accordingly. Qiskit already parses OpenQASM
2.0/3.0 natively (`qiskit.qasm2.load()` / `qiskit.qasm3.load()`), and a
`qiskit.QuantumCircuit` object serves directly as our Quantum IR. The `lexer/`,
`parser/`, and `ir/` folders exist in the repo for architectural clarity (and to
mirror course terminology from Compiler Design), but should be thin wrappers
around Qiskit's own parsing, not custom implementations. Do not build a
hand-written tokenizer/grammar here — it's out of scope and Qiskit already
solves it correctly.

## Core Design Principle

**LLM = Planner**
The LLM receives circuit features and a catalogue of available passes. It
selects a subset of passes, orders them, and provides a natural-language
justification for each choice. The LLM never modifies the circuit directly.

**Compiler = Executor**
A validator checks the LLM's output is well-formed (known pass IDs, valid
list format) before anything runs. Qiskit's pass manager then actually
executes the validated sequence, performing all real circuit transformations.

This separation is intentional: end-to-end LLM code generation (an LLM
directly producing hardware assembly/code with no intermediate validation)
has been shown to have low success rates (see Zhang et al., IJCNN 2025, in
references below). Constraining the LLM to planning/selection only, with a
validated compiler as executor, avoids this failure mode.

---

## The Six Passes

| ID | Name | Notes |
|----|------|-------|
| P1 | Redundant Gate Removal | Map to Qiskit's existing passes where possible (e.g. `RemoveDiagonalGatesBeforeMeasure`, custom identity removal). Deliberately narrow — catches single identity-equivalent gates and pre-measurement diagonal gates only; does NOT catch adjacent duplicate pairs like `h;h`/`x;x` (that's P2's job, by design, to keep the two passes non-overlapping). See `docs/reference/passes/redundant_gate_removal.txt` |
| P2 | Inverse Gate Cancellation | Qiskit has `InverseCancellation` built in — wrap it, don't reimplement. Its default gate list does not include parametrized rotations (RZ/RX/RY), so an `RZ(θ); RZ(-θ)` pair is cancelled by neither P1 nor P2 |
| P3 | Rotation Gate Merging | Qiskit's `Optimize1qGatesDecomposition` / `CommutativeCancellation` cover much of this. Note it's a full re-synthesis pass (recomputes each single-qubit run's net unitary in a target basis), not a narrow "merge rotations" pass — it can incidentally subsume P1/P2's effect on some circuits, but not in general. See `docs/reference/passes/rotation_merging.txt` |
| P4 | Gate Pattern Simplification | Wraps Qiskit's `TemplateOptimization` with a curated set of 3-5 qubit NCT (NOT/CNOT/Toffoli) identity templates — deliberately excludes the trivial 2-qubit templates that would duplicate P2. See `docs/reference/passes/gate_pattern_simplification.txt` |
| P5 | Circuit Depth Reduction | Wraps Qiskit's `Collect2qBlocks` + `ConsolidateBlocks` + `UnitarySynthesis(basis_gates=["u3","cx"])` — consolidates same-qubit-pair gate runs into blocks and re-synthesizes each to its minimal form, then decomposes back into real gates. Chosen over `CommutativeCancellation` (tried first) because cancellation-based depth reduction is only a side effect that happens when cancelled gates land on the critical path — see `docs/reference/passes/depth_reduction.txt` for a concrete depth=7->7 no-op counter-example |
| P6 | Unnecessary Operation Removal | Wraps Qiskit's `RemoveBarriers` + `RemoveResetInZeroState` — both provably no-effect under equivalence rules, and neither overlaps P1's single-gate/pre-measurement scope. See `docs/reference/passes/operation_removal.txt` |

**Rule of thumb for implementation:** before writing a pass from scratch, check
if Qiskit's `qiskit.transpiler.passes` module already implements it. Wrap
existing Qiskit passes rather than reinventing gate-cancellation/merging logic
by hand — this is a semester project, not a transpiler research paper.

---

## LLM Interface

**Prompt** (`llm/prompt.py`): Takes circuit features (dict) + `PASS_CATALOGUE`
(dict of ID → name), returns a structured prompt string. The LLM must return
a structured pass sequence (ordered list of pass IDs) plus a reason for each.
Expected output format (JSON, to make validation easy):

```json
{
  "sequence": ["P2", "P3", "P1", "P5"],
  "reasoning": {
    "P2": "many adjacent inverse gate pairs detected",
    "P3": "several consecutive same-qubit rotations found",
    "P1": "redundant gates remain after cancellation",
    "P5": "long contiguous run of operations confined to the same qubit pair enables block consolidation and unitary re-synthesis"
  }
}
```

**Validator** (`llm/validator.py`): Validates that returned pass sequences are non-empty lists of unique valid pass IDs belonging to `VALID_PASSES`, that `reasoning` keys exactly match the selected `sequence` entries, and defensively parses/rejects malformed JSON before execution.

**LLM provider:** Google Gemini via the `google-genai` SDK, model
`gemini-3.5-flash-lite` by default (overridable with the `GEMINI_MODEL` env
var). `gemini-2.5-flash-lite` was the first choice but now returns 404 ("no
longer available to new users"), so the default moved to Google's suggested
replacement. Switched from OpenAI (`gpt-4o-mini`) by team decision; OpenAI is fully
removed, not kept as a fallback provider.

**LLM Client** (`llm/client.py`): Calls `client.models.generate_content` with
`SYSTEM_PROMPT` as the `system_instruction`, temperature 0, and
schema-constrained structured output (`response_mime_type="application/json"`
plus a `response_schema` built from `PASS_CATALOGUE`). Unlike OpenAI's
`json_object` mode, which only guaranteed syntactically valid JSON, the schema
constrains decoding to the `{"sequence": [...], "reasoning": {...}}` shape:
both keys required, `sequence` a non-empty array whose items are enum-limited
to the known pass IDs, `reasoning` an object of per-pass strings. The schema
cannot express "no duplicate passes" or "reasoning keys exactly match
`sequence`", so the raw response text still goes through
`llm/validator.py`'s `parse_and_validate` unchanged. The API key is read from
`GEMINI_API_KEY` (`.env` via python-dotenv). On any failure — validation
failure, `google.genai.errors.APIError` (`ClientError` 4xx incl. 429 rate
limits, `ServerError` 5xx), transport error, missing key, or empty response
text — it retries once, then falls back to the deterministic baseline
(`["P1", "P2", "P3", "P4", "P5", "P6"]` with `BASELINE_REASONING`,
`source="baseline_fallback"`). The SDK's own HTTP retries are left at their
default (off), so the client's single retry is the only one. Automatic
function calling (AFC) is explicitly disabled in the request config: no tools
are passed, and leaving it enabled made the SDK log a "Direct use of automatic
function calling (AFC) ... is not recommended" warning on each run.

---

## Phase 3 Failure Analysis & Validator Capability Evaluation

The Phase 3 failure analysis subsystem (`experiments/failure_analysis.py`) establishes two distinct, decoupled evaluation workflows:

### Flow A: Observed Transcript Analysis (Empirical Phase 2 Transcripts)
- **Input**: Logged LLM interaction records from `results/llm_transcripts.jsonl`.
- **API Exception Isolation**: Transport-level `API_EXCEPTION` events (e.g. server timeout, network disconnect) occur before the model returns text. They are reported separately in `api_exception_count` and `api_exception_rate` and strictly excluded from structural validation metrics.
- **Structural Failure Taxonomy**: Evaluates response syntax and schema defects across:
  `INVALID_JSON`, `INVALID_TOP_LEVEL_STRUCTURE`, `MISSING_REQUIRED_KEYS`, `INVALID_SEQUENCE_TYPE`, `EMPTY_SEQUENCE`, `UNKNOWN_PASS_ID`, `DUPLICATE_PASS`, `MISSING_REASONING`, `EXTRA_REASONING_KEY`, `INVALID_REASONING_VALUE`.
- **Observed Validator Rejection Rate**: Measures the percentage of observed structural errors caught by the validator in recorded runs:
  $$\text{validator\_rejection\_rate\_on\_observed\_structural\_failures} = \frac{\text{validator\_caught\_attempts}}{\text{structurally\_invalid\_attempts}}$$
- **Request-Level Retry Tracking**: Groups multi-attempt retries by explicit `request_id` (if present) or normalized `circuit_id` to evaluate:
  $$\text{retry\_recovery\_rate} = \frac{\text{retry\_recovered\_requests}}{\text{retry\_triggering\_requests}}, \quad \text{fallback\_rate} = \frac{\text{unrecovered\_fallback\_requests}}{\text{total\_requests}}$$

### Flow B: Independent Validator Capability Experiment
- **Input**: `DEFAULT_KNOWN_INVALID_CORPUS` (10 known-invalid cases covering all structural defect categories + 2 valid control cases).
- **Execution**: Benchmarks the actual validator (`llm.validator.parse_and_validate`) directly on the test corpus.
- **Primary Metric**:
  $$\text{validator\_catch\_rate\_known\_invalid} = \frac{\text{known-invalid cases caught}}{\text{total known-invalid cases}}$$
  (Returns `None` / `N/A` if total known-invalid cases is 0).

### Semantic Reasoning Heuristic (3-State Model)
- **Scope**: A lightweight deterministic heuristic checking factual assertions against measured Phase 2 circuit features (`adjacent_inverse_pair_count`, `consecutive_rotation_count`, `two_qubit_gate_count`). It is not a natural-language model or LLM judge.
- **State Model**:
  - `SUPPORTED`: `claim_supported = true` (positive assertion matched measured feature $>0$).
  - `SUSPICIOUS`: `claim_supported = false` (positive assertion contradicted by measured feature $==0$).
  - `NOT_CHECKABLE`: `claim_supported = null` (negated claims such as *"no inverse pairs"*, vague quantifiers like *"many"*, or general non-assertive reasoning).
- **Handoff Boundary**: M3 owns the final formal explanation-consistency scoring metric and project-wide benchmark evaluation.

---

## Evaluation

Compare, for each test circuit:
- Original (unoptimized) circuit
- Fixed pass order (`evaluation/baseline.py` — currently `[P1..P6]` in order)
- LLM-selected order

Metrics (`evaluation/metrics.py` and `evaluation/benchmark.py`):
- Total gate count
- Circuit depth
- Two-qubit / CNOT gate count
- Compilation/runtime overhead
- **Explanation Consistency** (`evaluation/explanation_consistency.py`): does
  the LLM's stated reason for choosing a pass match what the pass actually
  measurably did to the circuit? Verified per-pass using
  `PassManager.run_with_states()`'s before/after circuit snapshots — e.g.,
  if the LLM says "P2 chosen because of inverse pairs," this checks both
  that the explanation mentions the right concept AND that the relevant
  metric (gate/CNOT count) actually decreased for that specific pass, not
  just the circuit overall. A keyword match only counts if it's *specific*:
  reasoning that's nothing but the pass's own canonical name (e.g.
  "Redundant Gate Removal" for P1, from the `PASS_NAMES` dict) doesn't earn
  credit, since several of `PASS_RULES`'s keywords are literally words from
  the pass's own name (`keyword_match_specific` vs. the raw
  `keyword_match_generic_or_specific`, kept for transparency). A second,
  independent route to specific credit is citing a real extracted circuit
  feature (`FEATURE_NAMES`: the `analyzer/feature_extractor.py` keys such as
  `consecutive_rotation_count`, plus a few explicit natural-language
  phrasings, none of which may echo a pass name). It exists because P3's
  mechanism words ("rotation", "merging") are nearly all its own name, so
  grounded P3 reasoning was otherwise scoring `UNEXPLAINED_EFFECT`. A
  diagnostic `specific_via` field (`"keyword"`, `"feature_reference"`,
  `"both"`, or `None`) records which route applied. When a cited feature
  is one of the pass's own tracked metrics (e.g. P2 citing `cnot_count`;
  `circuit_depth` maps to the `depth` metric), the measurable-effect check
  requires one of those cited metrics to have decreased, reported as
  `claimed_metrics`. Keyword-only explanations still accept any tracked
  metric decreasing. Each pass's
  result also reports a four-value `state` (`CONSISTENT`, `NO_OP` —
  specific match but no measurable effect, `UNEXPLAINED_EFFECT` — measurable
  effect but no specific match, `CONTRADICTED` — neither) instead of
  collapsing "pass had nothing to do" and "explanation was wrong" into the
  same `consistent=False`; `consistent` stays a bool, exactly
  `state == "CONSISTENT"`. See
  `docs/reference/evaluation/explanation_consistency.txt`.
  `main.py` only scores this for genuine LLM output: on a
  `baseline_fallback` run (LLM call failed, or its sequence failed
  validation) the LLM arm is recorded as unscored (`score: None`, with a
  `reason`) rather than graded against text it didn't produce. The fixed
  baseline arm is still scored the same way, using `llm/client.py`'s
  `BASELINE_REASONING` — that text names each pass directly (e.g.
  "Baseline fallback: Inverse Gate Cancellation"), but since name-echoes no
  longer earn specific keyword credit, it now scores mostly
  `UNEXPLAINED_EFFECT`/`CONTRADICTED` rather than passing almost
  automatically. `main.py` still labels this a **canned-reasoning control**,
  not a fair comparison to the LLM arm's free-text reasoning, both in its
  printed summary and via a `note` field on the saved
  `baseline_explanation_consistency` JSON.

---

## Current Implementation Status (update as you go)

- [x] Project scaffold / folder structure
- [x] Prompt template (`llm/prompt.py`)
- [x] Basic validator & comprehensive schema validator (`llm/validator.py`)
- [x] Pass manager execution loop (`optimizer/pass_manager.py`), now with
      graceful per-pass failure handling — an exception (or unknown pass
      ID) is caught, logged, and skipped rather than crashing the run.
      Also exposes `run_with_states()` alongside `run()`, returning
      per-pass before/after circuit snapshots (independent copies) plus a
      success flag, for M3's `evaluation/explanation_consistency.py` to
      check LLM explanations against what a pass actually did; see
      `docs/reference/optimizer/pass_manager.txt`
- [x] Actual LLM API integration with retry, fallback & logging
      (`llm/client.py`, `llm/logger.py`) — connects to the Gemini API
      (`gemini-3.5-flash-lite`) using schema-constrained structured JSON
      output, temperature 0, secure `.env` key loading,
      single-attempt retry on failure, and deterministic baseline
      fallback. `main.py` imports and calls it (`llm.client.select_passes`)
- [x] Parsing layer implemented — `parser/load_qasm()` / `load_qasm_string()`
      are thin wrappers over `qiskit.qasm2`; `ir.QuantumIR` aliases
      `qiskit.circuit.QuantumCircuit` as the project's IR; `lexer/` is
      intentionally left empty (no hand-written tokenizer)
- [x] Six passes implemented — **P1-P6 all done.** P1 (Redundant Gate
      Removal), P2 (Inverse Gate Cancellation), P3 (Rotation Gate Merging)
      from Phase 1; P4 (Gate Pattern Simplification / `TemplateOptimization`
      + curated NCT templates), P5 (Circuit Depth Reduction /
      `Collect2qBlocks` + `ConsolidateBlocks` + `UnitarySynthesis`), P6
      (Unnecessary Operation Removal / `RemoveBarriers` +
      `RemoveResetInZeroState`) from Phase 2. Each wraps existing
      `qiskit.transpiler.passes`, registered in `passes.pass_registry`,
      verified to run standalone on `input/example.qasm` and to genuinely
      transform a purpose-built circuit where relevant — see
      `tests/test_passes.py` and each pass's `docs/reference/passes/*.txt`
- [x] Equivalence checking (`optimizer/equivalence.py`) — verifies an
      optimized circuit stays functionally identical to the original via
      `Operator.equiv()` (correctly handles global-phase differences,
      unlike exact matrix equality); usable per-pass
      (`check_pass_equivalence`) or on a full pipeline's output
      (`check_pipeline_equivalence`); raises a clear
      `EquivalenceCheckError` for non-unitary circuits (measurement/
      reset) rather than an opaque Qiskit error or a silent wrong answer
      — see `docs/reference/optimizer/equivalence.txt`
- [x] Full feature extraction with 2-qubit count, histogram, inverse pairs,
      rotation runs, parallelism ratio, and same-qubit-pair block length
      (`analyzer/feature_extractor.py`)
- [x] Full metrics — extended with two-qubit/CNOT count and runtime by M3
      (`evaluation/benchmark.py`, `evaluation/metrics.py`); explanation
      consistency scoring implemented in
      `evaluation/explanation_consistency.py` (see `docs/reference/evaluation/`)
- [x] Lexer/parser decision — confirmed with team NOT to hand-roll; use
      Qiskit's native QASM loader (`lark` removed from `requirements.txt`)
- [x] `main.py` wired end-to-end — parse -> extract features -> call LLM
      -> validate -> run passes (via `PassManager.run_with_states()`,
      capturing per-pass before/after states) -> equivalence check ->
      metrics -> explanation-consistency scoring
      (`evaluation.explanation_consistency.verify_explanations()`) ->
      print/save comparison against the fixed baseline, now including
      per-pass consistency + score for both arms. (Previously `main.py`
      called the plain `run()` method, so `verify_explanations()` was
      implemented and tested but never actually invoked by the pipeline;
      this is now fixed.) The LLM arm is only scored on genuine LLM
      output — a `baseline_fallback` run (failed LLM call, or a sequence
      that failed `validate_sequence`) leaves it unscored
      (`score: None` + a `reason`) instead of grading canned text. The
      fixed-baseline arm is scored too, using `llm.client
      .BASELINE_REASONING`, but flagged (in the printed summary and via a
      `note` field in the saved JSON) as a canned-reasoning control, not a
      fair comparison to the LLM arm's free-text reasoning — see
      "Evaluation" above.
- [x] Test suite, M1 scope (Phase 3) — `tests/test_passes.py` now covers a
      "does something" AND a "does nothing" case for every one of P1-P6;
      `tests/test_equivalence.py` adds a deliberately-broken-pass test
      (proves the equivalence safety net actually flags a bad transform,
      not just that it passes on correct code) at both the single-pass
      and full-pipeline level; `tests/test_edge_cases.py` covers empty
      circuits, single-gate circuits, measurement-only circuits, and a
      reset-only circuit; `tests/test_scaling.py` verifies all six passes
      and full-pipeline equivalence on 8-12 qubit circuits (see "Phase 3
      Scaling Notes" below). `tests/test_pass_manager.py` also now covers
      `run_with_states()` (normal, failing-pass, and empty-sequence cases)
- [x] LLM unit test suite (`tests/test_llm_*.py`,
      `tests/test_feature_extractor.py`, `tests/test_determinism.py`,
      `tests/test_failure_analysis.py`)
- [x] Determinism experiment framework (`experiments/determinism.py`)
- [x] LLM failure mode categorization, validator catch rate & semantic
      analysis (`experiments/failure_analysis.py`)
- [x] Reproducibility, M1 scope (Phase 3) — `requirements.txt` now pins
      exact installed versions (`qiskit==2.5.2`, `matplotlib==3.11.1`,
      `pandas==3.0.3`, `python-dotenv==1.2.2`, `google-genai==2.25.0`
      (replaced `openai==3.7.0` in the Gemini switch),
      `pytest==9.1.0`); reviewed `passes/`/`optimizer/` for
      non-determinism (no RNG/seeding anywhere; pass execution order is
      always driven by the explicit `sequence` list, never dict
      iteration order) and documented the one deliberately-fixed numeric
      parameter (`circuits_equivalent`'s `rtol`/`atol` defaults) and the
      known out-of-scope non-determinism sources (BLAS/platform floating
      -point rounding, untracked transitive deps) in
      `docs/reproducibility.md`. LLM-side determinism/seeding is M2 scope
      (`docs/roadmap.md` Phase 2 M2)
- [x] Larger-circuit testing, M1 scope (Phase 3) — see "Phase 3 Scaling
      Notes" below; `input/qft_10q.qasm` (10 qubits) and
      `input/redundant_12q.qasm` (12 qubits) added
- [ ] Experiment scripts — `experiments/determinism.py` and
      `experiments/failure_analysis.py` implemented (M2); a Phase-3-wide
      comparison/aggregation script across the full circuit set is still
      open

---

## Phase 3 Scaling Notes (M1)

Per `docs/roadmap.md` Phase 3 M1 ("test on larger circuits, 8-12 qubits").
Two new circuits were added to `input/` for this:
`qft_10q.qasm` (10-qubit Quantum Fourier Transform, 250 gates, depth 72 —
a realistic, densely-entangled circuit with no deliberately-planted
redundancy) and `redundant_12q.qasm` (12 qubits, 138 gates, depth 42 —
the `example.qasm` idea scaled up, with dense deliberate redundancy:
adjacent inverse pairs, identity-equivalent rotations, consecutive-rotation
runs, an embedded NCT template identity, and entangling CX runs, so P1-P6
each have real work to do). Numbers below are from one run on the
development machine (Windows, Python 3.13.5, qiskit 2.5.2) — treat exact
timings as illustrative, not a guaranteed bound on other hardware; see
`tests/test_scaling.py` to reproduce.

**Correctness holds at this scale.** All six passes ran without error on
both circuits, individually and via the full `PassManager` pipeline, and
`check_pipeline_equivalence`/`circuits_equivalent` (`Operator.equiv()`)
confirmed the optimized output stayed equivalent to the original in every
case — no false negatives or silent breakage.

**Performance does NOT hold uniformly — two specific bottlenecks, both
worth knowing about before running experiments at this scale:**

1. **P4 (`TemplateOptimization`) scales far worse than P1/P2/P3/P5/P6.**
   Standalone, on the *unreduced* input circuit: ~1.4 ms on the 2-qubit
   `example.qasm`, ~10.5 s on `redundant_12q.qasm` (12 qubits, 138 gates),
   ~46.6 s on `qft_10q.qasm` (10 qubits, 250 gates) — a ~30,000x slowdown
   for a ~35x increase in gate count. Every other pass stayed in the
   single-digit-millisecond range on both large circuits. **Pass order
   matters a lot for P4's real-world cost**: run after P1-P3 have already
   shrunk the circuit (as happens in the normal P1→P6 pipeline), P4's
   share of the full `redundant_12q.qasm` pipeline run dropped to a
   fraction of its 10.5 s standalone cost (full 6-pass pipeline: 3.3 s
   total). Scheduling cheap reductive passes before P4 is a real,
   measurable optimization for pipeline wall-clock time, not just a
   theoretical one.
2. **Operator-based equivalence checking is the single most expensive
   step at 12 qubits, and it's exponential by construction.**
   `Operator(circuit)` construction time: ~1 ms at 2 qubits, ~5.3-6.7 s at
   10 qubits, ~37-39 s at 12 qubits (a 2^n × 2^n matrix, so ~4x cost per
   added qubit is expected, not a bug). `circuits_equivalent` builds two
   of these per call. This means the *safety net itself* is already the
   dominant cost of a full pipeline run by 12 qubits — the roadmap's
   declared "8-12 qubits" ceiling for Phase 3 is close to where exact
   `Operator`-based checking stops being practical for routine/CI use;
   anything meaningfully past it (14+ qubits) would need a different
   equivalence strategy (e.g. sampling-based or restricting to
   structural/simulator-based checks) rather than this module's exact
   approach. Not a change made in this phase — flagging it as a known
   ceiling for whoever scales circuit size further.

**One genuine negative result, reported per `docs/roadmap.md`'s "don't
hide negative results" rule:** on `qft_10q.qasm`, P4 left gate counts
completely unchanged (`u3`/`cx` counts identical before and after — it
found no NCT template matches, unsurprising since QFT has no NOT/CNOT/
Toffoli-style structure) but still **increased circuit depth from 72 to
88** (+22%), and neither P5 nor P6 recovered it afterward. The result
remains functionally correct (`circuits_equivalent` verified `True`
throughout, confirmed at every intermediate step), so this is not a
correctness bug — it's a case where the current pipeline's "optimization"
made a real circuit strictly worse on a metric this project explicitly
measures, while spending ~46 s doing it and finding nothing to show for
it. Worth keeping in mind for Phase 3's write-up ("we didn't beat X on
raw optimization" framing) and worth re-checking if `TemplateOptimization`
or its template set changes later. By contrast, on `redundant_12q.qasm`
the full pipeline behaved exactly as intended: depth went 42 → 41 → 37 →
34 → 34 → 34 → 34 across P1→P6, monotonically non-increasing, ending at a
19% depth reduction and a real gate-count drop in every pass except P5/P6
(which had nothing left to do by that point).

`tests/test_scaling.py` encodes the correctness half of this (all six
passes run error-free + full-pipeline equivalence holds) as real,
reproducible tests; it's deliberately kept out of `tests/test_passes.py`
et al. because it is slow (~60-130 s total, dominated by the two
bottlenecks above) — see that file's docstring for how to run it
separately from the fast suite.

---

## Web app (optional, not part of the pipeline)

`webapp/` is a small localhost-only Streamlit viewer. It is a convenience
layer, not a pipeline stage: nothing outside `webapp/` imports it, and it
has no pipeline, pass, prompt, scoring, or metric logic of its own. The
**Run** tab calls `main.run_pipeline(path, save=False)` on a background
thread and renders the dict it returns; the **History** tab renders saved
`results/*comparison.json` and `results/determinism*.json` files and makes
no API calls. A `baseline_fallback` run is shown with a banner and its LLM
arm as "not scored", and the fixed-baseline arm's score is labelled a
canned-reasoning control using the `note` already in the result.

Its one dependency (`streamlit`) is pinned separately in
`webapp/requirements.txt`, so the pipeline's `requirements.txt` is
unchanged. Start it from the project root with `python -m webapp`
(binds to `127.0.0.1`; the app refuses to render on any other address).
Tests live in `webapp/tests/` and are run with
`python -m pytest webapp/tests -q` — they are not collected by
`python -m pytest tests/`. See `docs/reference/webapp/`.

---

## References

1. D. Mills, I. Williams, J. Swain, G. Matos, E. Rinaldi, and A. Koziell-Pipe,
   "Reinforcement Learning for Adaptive Composition of Quantum Circuit
   Optimisation Passes," arXiv:2601.21629, 2026.
2. N. Quetschlich, L. Burgholzer, and R. Wille, "MQT Predictor: Automatic
   Device Selection with Device-Specific Circuit Compilation for Quantum
   Computing," arXiv:2310.06889, 2024.
3. M. Zhong, X. Ren, J. Cheng, S. Li, and Z. Liang, "QuTuner: Feature- and
   Learning-Guided Optimization Pass Tuning for Quantum Compilers,"
   arXiv:2607.04586, 2026.
4. H. Zhang, S. Gao, Y. Liu, M. Xing, Y. Wu, and C. Zhao, "Exploring the
   Feasibility of End-to-End Large Language Model as a Compiler," in Proc.
   IJCNN, 2025.

---

## Documentation Requirement: Reference Files

**Every code file must have a matching `.txt` reference file** under
`docs/reference/`, mirroring the source tree structure (e.g.
`llm/prompt.py` → `docs/reference/llm/prompt.txt`).

Each reference file must include:
- **FILE**: path to the code file
- **PURPOSE**: 1-2 sentences on what the file is responsible for
- **DEPENDENCIES**: internal (other project files) and external (libraries)
- **FUNCTIONS / CLASSES**: for each one — signature, what it does, what
  each input parameter expects (type/format/example), what's returned
  (including structure if a dict/object), side effects, and errors it
  can raise
- **USED BY**: which other files call into this one
- **STATUS**: implemented / partial / stub, and what's missing if not done
- **NOTES**: assumptions, known limitations, anything a teammate or another
  AI tool should know before modifying the file

**Whenever you create or meaningfully edit a code file, create or update
its matching reference file in the same commit.** This is what lets any
team member — or a fresh AI tool session with no memory of prior work —
understand the whole codebase by reading `docs/reference/` without
opening every source file.

## Ground Rules for AI Coding Tools (Claude Code / Antigravity / Codex)

If you are an AI tool picking up this repo mid-project:
1. Read this file fully before writing or restructuring any code.
2. Do not rename existing folders, files, or function signatures without
   updating this doc to match.
3. Do not add a hand-written lexer/parser — use Qiskit's native OpenQASM
   loading (see "Key Design Decision: Parsing" above).
4. Before implementing a pass from scratch, check if Qiskit's
   `qiskit.transpiler.passes` already provides it.
5. Keep the LLM strictly as a planner (selects/orders passes + explains) —
   never let it directly rewrite circuit code.
6. Update the "Current Implementation Status" checklist above after
   completing any task.
7. Create/update the matching `docs/reference/` `.txt` file for any code
   file you create or edit (see "Documentation Requirement" above).
