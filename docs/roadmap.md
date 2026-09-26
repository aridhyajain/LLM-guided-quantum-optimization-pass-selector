# Project Roadmap — 3 Phases

Personal checkpoints, not review dates. Percentages are cumulative project completion.

**Members:** M1 (Quantum / Passes) · M2 (LLM) · M3 (Evaluation / Research)

Phase 1 is deliberately shared — the foundation blocks everyone, so all three
build it together. Phases 2 and 3 split into domains.

---

## Phase 1 — 40% : "Thin slice that runs end to end"

**Goal:** One circuit goes in, an LLM picks a pass order, passes actually run,
metrics come out. Small and rough, but *complete* — no stubs left in the main path.

The point of this phase is to prove the pipeline connects. Depth comes later.

### M1 — Parsing + first 3 passes
- Use the team-confirmed Qiskit-native QASM loading approach described in `architecture.md`;
  do not add a hand-written lexer/parser or Lark dependency
- Implement **P1 (Redundant Gate Removal)**, **P2 (Inverse Cancellation)**,
  **P3 (Rotation Merging)** — wrap Qiskit's `transpiler.passes` where they exist
- Register them in `pass_registry` so `pass_manager.py` can execute them
- Confirm each pass runs standalone on `input/example.qasm` without errors

### M2 — Live LLM call + validator wiring
- Wire the actual LLM API call (`llm/` — new module, e.g. `client.py`). Originally
  built on OpenAI; the team has since switched to Gemini (`google-genai`,
  `gemini-3.5-flash-lite`), see `architecture.md` "LLM Interface"
- Load the API key from `.env` via `python-dotenv`. **Never hardcode it**
- Enforce the JSON output contract from `architecture.md` (`sequence` + `reasoning`)
- Wire `validator.py` into the live path: reject unknown pass IDs, malformed JSON,
  and `reasoning` keys that don't match `sequence`
- Add a retry-on-invalid-output path (one retry, then fall back to baseline order)
- Set temperature to 0 for reproducibility — this matters for Phase 3 experiments

### M3 — Circuit set + baseline harness
- Collect **10–15 starter circuits** (QASMBench or hand-written; small, 2–5 qubits)
  into `input/`, with a short note on what each one exercises
- Extend `evaluation/metrics.py` with **two-qubit / CNOT count** and **runtime**
- Build the comparison harness in `experiments/`: run original vs. fixed baseline
  vs. LLM sequence over all circuits, dump results to `results/`
- Produce one summary table (pandas) — no plots needed yet

**Phase 1 is done when:** `python main.py` on any circuit in `input/` produces an
LLM-selected sequence, executes it, and prints a comparison against the fixed
baseline. Commit and tag this — it's your fallback if later work breaks something.

---

## Phase 2 — 70% : "Real system, real data"

**Goal:** All six passes, rich features, enough circuits and runs that the numbers
mean something.

### M1 — Remaining passes + correctness
- Implement **P4 (Gate Pattern Simplification)**, **P5 (Depth Reduction)**,
  **P6 (Unnecessary Operation Removal)**
- Add **equivalence checking** — verify optimized circuits are functionally
  identical to originals (Qiskit's `Operator` comparison for small circuits).
  This is non-negotiable: an optimizer that silently breaks circuits is worthless,
  and a panelist *will* ask how you know the output is still correct
- Handle pass failures gracefully (a pass that errors shouldn't kill the run)

### M2 — Prompt quality + feature-aware prompting
- Expand `analyzer/feature_extractor.py`: CNOT count, gate-type histogram,
  inverse-pair count, consecutive-rotation count, parallelism/depth ratio
  *(coordinate with M1 — some of this needs circuit-structure knowledge)*
- Feed the richer features into the prompt; iterate on prompt wording
- Log every LLM call (prompt, raw response, parsed output) to `results/` —
  you'll need these transcripts for Phase 3's explanation scoring
- Measure determinism: run the same circuit N times, record how often the
  sequence differs. This is a known Q&A question — have the number ready

### M3 — Scale up + analysis
- Grow the circuit set to **30–50 circuits** across varied structures and sizes
- Add a third comparison arm: **Qiskit's own O2/O3 optimization level**, so you're
  measured against a real compiler, not just your own hand-made baseline
- Run the full sweep; produce plots (gate count, depth, CNOT reduction, runtime)
- Flag where the LLM *loses* to the baseline — negative results are findings,
  and hiding them is the fastest way to lose credibility in a review

**Phase 2 is done when:** all six passes work and are verified correct, features
are rich, and you have plots over 30+ circuits against three baselines.

---

## Phase 3 — 100% : "Explainability, the actual contribution"

**Goal:** The explanation-consistency metric — the part that makes this project
yours and not a reimplementation of prior work.

### M3 — Explanation consistency (lead)
- Implement the scoring from `architecture.md`: for each pass the LLM chose,
  check whether its stated reason matches measured circuit behavior
  (e.g. LLM says "many inverse pairs" → did inverse pairs actually exist, and
  did P2 actually remove them?)
- Define the rubric precisely and write it down — this is a *defined* metric,
  not a vibe. Ambiguity here is the easiest thing for a panel to poke at
- Score every logged run from Phase 2; report the distribution

### M2 — Explanation quality + failure analysis
- Categorize observed LLM failure modes: syntax errors, structural schema defects, unknown/duplicate passes, reasoning mismatches.
- Separate transport-level API exceptions from structural response failures.
- Analyze request-level retry recovery and baseline fallback behavior.
- Perform deterministic feature-grounded semantic claim analysis using an unambiguous 3-state model (`SUPPORTED`, `SUSPICIOUS`, `NOT_CHECKABLE`).
- Benchmark validator capability against an independent deterministic known-invalid test corpus across all 10 structural failure categories.
- Report independent validator catch rate (`validator_catch_rate_known_invalid`) separately from observed transcript rejection statistics.

### M1 — Robustness + reproducibility
- Test on larger circuits (8–12 qubits) to check the approach doesn't collapse
- Make runs reproducible: fixed seeds, pinned versions in `requirements.txt`,
  a documented "how to reproduce our results" section
- Fill in `tests/` — at minimum, one test per pass confirming it preserves
  circuit equivalence

### All three — write-up
- Final report / PPT: motivation → gap → method → results → honest limitations
- Cover the negative results and failure modes explicitly. The honest framing
  ("we didn't beat RL on raw optimization; we added explainability at zero
  training cost") is stronger than an overclaim a panelist can puncture

**Phase 3 is done when:** you can state, with numbers, how often the LLM's stated
reasoning matched reality — and you can explain what happened when it didn't.

---

## Cross-cutting rules

- **Commit before switching AI tools** (Claude Code / Antigravity / Codex). Small,
  frequent commits; the tools drift from each other otherwise
- **Update `architecture.md`** whenever a design decision changes — it's the
  source of truth all three tools and any new chat session read first
- **Tag the end of each phase** (`git tag phase-1`) so there's always a working
  fallback
- **Don't fabricate numbers.** Every figure in the final report traces to a run
  in `results/`
