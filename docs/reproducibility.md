# Reproducibility

Scope: this document covers the parts of the pipeline M1 owns —
`passes/`, `optimizer/`, `parser/`, `ir/`, and `tests/`. LLM-side
determinism/seeding (temperature, sampling, retries) is M2's concern —
see `docs/roadmap.md` Phase 1 M2 ("Set temperature to 0 for
reproducibility") — and is not covered here.

## Setup

1. Use Python 3.13 (developed and tested against 3.13.5).
2. Create a virtual environment and install pinned dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # or .venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```

3. Verify what actually got installed matches `requirements.txt`:

   ```bash
   pip freeze | grep -iE "qiskit|google-genai|python-dotenv|matplotlib|pandas|pytest"
   ```

   If any version differs from `requirements.txt`, reinstall with
   `pip install -r requirements.txt --force-reinstall` rather than
   proceeding on a mismatched environment — this project does not pin
   transitive dependencies (e.g. `numpy`, the actual BLAS/LAPACK backend
   underneath it), so results should still be treated as
   platform-influenced at the level of floating-point rounding (see
   "Known non-determinism sources" below), even with the direct
   dependencies above pinned exactly.

4. Run the test suite to confirm the environment is sound before trusting
   any results:

   ```bash
   pytest tests/
   ```

## Fixed parameters relevant to this project's scope

- **Equivalence-checking tolerances** (`optimizer/equivalence.py`):
  `circuits_equivalent(..., rtol=1e-5, atol=1e-8)`, forwarded to Qiskit's
  `Operator.equiv()`. These are fixed defaults, not tuned per circuit or
  per run — a pass/pipeline is judged equivalent or not against the same
  two numbers every time. If a future circuit needs looser/tighter
  tolerances, pass them explicitly at the call site rather than editing
  the defaults, so existing call sites don't silently change behavior.
- **No RNG or seed is used anywhere in `passes/`, `optimizer/`, or
  `parser/`.** All six passes (P1-P6) wrap deterministic Qiskit
  transpiler passes (gate-matrix comparisons, template matching, block
  consolidation + unitary synthesis via the KAK/Cartan decomposition,
  barrier/reset removal) — none of them sample or shuffle. Given the same
  input circuit and the same installed Qiskit version, a pass's output is
  the same gate sequence every run. (Confirmed by inspection; there is no
  `import random`, `numpy.random`, or `.seed(` anywhere under `passes/`
  or `optimizer/`.)
- **Pass ordering is never inferred from unordered data structures.**
  `passes.pass_registry` and `optimizer.pass_manager.PassManager.run()`
  both execute passes in the exact order given by the `sequence` list
  argument (from `evaluation.baseline.FIXED_SEQUENCE` or the LLM's
  validated output) — Python dicts preserve insertion order since 3.7,
  and `pass_registry`'s insertion order matches the literal P1-P6 lines
  in `passes/__init__.py`, but no code path relies on that order for
  anything other than convenience iteration in tests/manual scripts; the
  actual execution order always comes from the explicit `sequence` list.

## Known non-determinism sources (out of this scope's control)

- **Floating-point rounding across platforms/BLAS backends.** Qiskit's
  `Operator` construction and `UnitarySynthesis`/KAK decomposition (used
  by P5) do real linear algebra; the *last few bits* of a resulting
  matrix or synthesized rotation angle can differ by machine epsilon
  across OS/CPU/BLAS combinations, even with identical Qiskit and NumPy
  versions. This is why `circuits_equivalent` uses a tolerance
  (`rtol=1e-5, atol=1e-8`) rather than exact equality — the pipeline is
  designed to tolerate this, not eliminate it.
- **Untracked transitive dependencies.** `requirements.txt` pins the five
  direct dependencies this project imports, but not `numpy`,
  `scipy`, or Qiskit's own compiled extensions. A different transitive
  version could in principle change a pass's exact output (e.g. a
  different unitary synthesis result that is *equivalent* but not
  *byte-identical*). Equivalence checking (`optimizer/equivalence.py`)
  is the safety net for this — re-run `pytest tests/` after any
  dependency change to confirm equivalence still holds project-wide.
- **LLM-side non-determinism** (temperature, sampling, provider-side
  model updates) is entirely out of `passes/`/`optimizer/`'s scope — see
  M2's work on `llm/client.py` and `docs/roadmap.md` Phase 2 M2's
  "measure determinism" task.

## Scaling notes (Phase 3, 8-12 qubit circuits)

See the "Phase 3 Scaling Notes" section in `docs/architecture.md` for
what was actually observed running all six passes on `input/qft_10q.qasm`
(10 qubits) and `input/redundant_12q.qasm` (12 qubits), compared to the
2-qubit `input/example.qasm` baseline — timings, any pass that behaved
differently at scale, and equivalence-check results.
