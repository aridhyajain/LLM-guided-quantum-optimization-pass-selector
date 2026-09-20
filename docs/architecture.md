# System Architecture

**Status:** Living document — this is the single source of truth for the project.
Update this file whenever a design decision changes, regardless of which tool
(Claude Code, Antigravity, Codex, or a fresh chat) made the change. Any AI 
coding tool working on this repo should read this file first before writing code.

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
| P1 | Redundant Gate Removal | Map to Qiskit's existing passes where possible (e.g. `RemoveDiagonalGatesBeforeMeasure`, custom identity removal) |
| P2 | Inverse Gate Cancellation | Qiskit has `InverseCancellation` built in — wrap it, don't reimplement |
| P3 | Rotation Gate Merging | Qiskit's `Optimize1qGatesDecomposition` / `CommutativeCancellation` cover much of this |
| P4 | Gate Pattern Simplification | Template-matching; check `TemplateOptimization` in Qiskit before writing custom logic |
| P5 | Circuit Depth Reduction | Consolidates and re-synthesizes contiguous runs of operations on the same qubit pair using `Collect2qBlocks` + `ConsolidateBlocks` + `UnitarySynthesis` |
| P6 | Unnecessary Operation Removal | Passes proven to have no effect under equivalence rules |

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

**LLM Client** (`llm/client.py`): Connects to OpenAI API using structured JSON output (`response_format={"type": "json_object"}`), temperature 0, secure `.env` key loading, single-attempt retry on failure, and deterministic baseline fallback (`["P1", "P2", "P3", "P4", "P5", "P6"]`).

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

Metrics (`evaluation/metrics.py` — currently only gate_count and depth, 
**needs extending** to include):
- Total gate count
- Circuit depth
- Two-qubit / CNOT gate count
- Compilation/runtime overhead
- **Explanation Consistency**: does the LLM's stated reason for choosing a 
  pass match what the pass actually measurably did to the circuit? (e.g., if 
  the LLM says "P2 chosen because of inverse pairs," verify inverse pairs 
  existed and were actually removed post-execution)

---

## Current Implementation Status (update as you go)

- [x] Project scaffold / folder structure
- [x] Prompt template (`llm/prompt.py`)
- [x] Basic validator & comprehensive schema validator (`llm/validator.py`)
- [x] Pass manager execution loop (`optimizer/pass_manager.py`)
- [x] Actual LLM API integration with retry, fallback & logging (`llm/client.py`, `llm/logger.py`)
- [ ] Six passes implemented (`passes/` is empty)
- [x] Full feature extraction with 2-qubit count, histogram, inverse pairs, rotation runs, parallelism ratio, and same-qubit-pair block length (`analyzer/feature_extractor.py`)
- [ ] Full metrics (only gate_count/depth so far — needs two-qubit count, 
      runtime, explanation consistency scoring)
- [x] Lexer/parser decision — confirmed with team NOT to hand-roll; use Qiskit's native QASM loader (`lark` removed from `requirements.txt`)
- [x] LLM unit test suite (`tests/test_llm_*.py`, `tests/test_feature_extractor.py`, `tests/test_determinism.py`, `tests/test_failure_analysis.py`)
- [x] Determinism experiment framework (`experiments/determinism.py`)
- [x] LLM failure mode categorization, validator catch rate & semantic analysis (`experiments/failure_analysis.py`)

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
