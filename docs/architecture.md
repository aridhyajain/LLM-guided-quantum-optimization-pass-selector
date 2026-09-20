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
    "P5": "independent gates can be reordered for parallelism"
  }
}
```

**Validator** (`llm/validator.py`): Currently checks that returned pass IDs are
non-empty and belong to the known `VALID_PASSES` set. To extend: also validate
that `reasoning` keys match `sequence` entries, and reject/retry on malformed 
JSON before ever reaching the pass manager.

**Not yet implemented:** the actual API call to an LLM provider. `prompt.py` 
only builds the prompt string — something needs to send it to an LLM API 
(e.g., Anthropic or OpenAI SDK) and parse the structured JSON response.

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
- [x] Basic validator (`llm/validator.py`)
- [x] Pass manager execution loop (`optimizer/pass_manager.py`), now with
      graceful per-pass failure handling — an exception (or unknown pass
      ID) is caught, logged, and skipped rather than crashing the run;
      see `docs/reference/optimizer/pass_manager.txt`
- [ ] Actual LLM API integration — implemented on `origin/m2-llm`
      (`llm/client.py`, not yet merged into this branch); `main.py`
      already imports and calls it (`llm.client.select_passes`), so
      `python main.py` will work once that branch merges — see
      `docs/reference/root/main.txt`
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
      `RemoveResetInZeroState`) from Phase 2. Each
      wraps existing `qiskit.transpiler.passes`, registered in
      `passes.pass_registry`, verified to run standalone on
      `input/example.qasm` and to genuinely transform a purpose-built
      circuit where relevant — see `tests/test_passes.py` and each
      pass's `docs/reference/passes/*.txt`
- [x] Equivalence checking (`optimizer/equivalence.py`) — verifies an
      optimized circuit stays functionally identical to the original via
      `Operator.equiv()` (correctly handles global-phase differences,
      unlike exact matrix equality); usable per-pass
      (`check_pass_equivalence`) or on a full pipeline's output
      (`check_pipeline_equivalence`); raises a clear
      `EquivalenceCheckError` for non-unitary circuits (measurement/
      reset) rather than an opaque Qiskit error or a silent wrong answer
      — see `docs/reference/optimizer/equivalence.txt`
- [ ] Full feature extraction (only qubits/gate_count/depth so far on
      this branch — a richer version with CNOT count, gate-type
      histogram, and adjacency/parallelism info already exists on
      `origin/m2-llm`, not yet merged here)
- [ ] Full metrics (only gate_count/depth so far — needs two-qubit count, 
      runtime, explanation consistency scoring)
- [x] Lexer/parser decision — confirmed with team NOT to hand-roll; use Qiskit's native QASM loader (`lark` removed from `requirements.txt`)
- [x] `main.py` wired end-to-end — parse -> extract features -> call LLM
      -> validate -> run passes -> equivalence check -> metrics -> print/
      save comparison against the fixed baseline. Blocked only on
      `llm/client.py` and a richer `evaluation/metrics.py` merging in
      from M2/M3 (see `docs/reference/root/main.txt`)
- [ ] Test suite — `tests/test_passes.py` now covers all six passes
      (standalone + a genuine-transformation test per P4/P5/P6);
      `tests/test_equivalence.py` and `tests/test_pass_manager.py` added
      for the equivalence-checking and graceful-failure-handling work
      above. Still needs: broader per-pass equivalence coverage across
      more circuit shapes, and coverage for `llm/`/`evaluation/` once
      those merge in (Phase 3 scope, `docs/roadmap.md`)
- [ ] Experiment scripts (`experiments/` is empty)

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
