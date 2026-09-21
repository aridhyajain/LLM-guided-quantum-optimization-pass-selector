# LLM-Guided Quantum Optimization Pass Selector

Quantum compilers typically apply a fixed, one-size-fits-all sequence of optimization passes to every circuit — but the *order* in which passes are applied significantly affects the final gate count and depth (the phase-ordering problem), and no single fixed sequence is optimal for all circuits.

This project explores whether a pretrained LLM, prompted with structural circuit features and a catalogue of available passes, can dynamically select and order optimization passes — and explain *why* — without any task-specific training, fine-tuning, or reinforcement learning.

The LLM acts purely as a **planner**: it decides which passes to apply and in what order, along with natural-language reasoning for each choice. A separate **validator** checks the LLM's output against the known pass catalogue before execution, and Qiskit's pass manager acts as the **executor**, actually transforming the circuit. The LLM-selected sequence is then benchmarked against a fixed default pipeline across gate count, circuit depth, two-qubit/CNOT count, and a novel **explanation consistency** metric that checks whether the LLM's stated reasoning matches the circuit's actual measured behavior.

Built as part of the Compiler Design (BCSE307L/P) course project.

## Pipeline

OpenQASM 2.0
→ Qiskit-native QASM loading
→ QuantumCircuit / Quantum IR
→ Circuit Analyzer (`analyzer/`)
→ LLM Pass Selector (`llm/`)
→ Pass Validator (`llm/validator.py`)
→ Pass Manager (`optimizer/`)
→ Optimization Engine (`passes/`)
→ Evaluation (`evaluation/`)

## Project Structure

- `input/` — OpenQASM circuits and benchmark inputs
- `lexer/` — architectural placeholder; no custom hand-written lexer (Qiskit-native parsing used)
- `parser/` — thin Qiskit-native parsing/loading wrapper or architectural placeholder
- `ir/` — QuantumCircuit-based intermediate representation
- `analyzer/` — circuit feature extraction
- `passes/` — six optimization passes
- `llm/` — prompt, LLM integration, and output validation
- `optimizer/` — pass manager and execution
- `evaluation/` — metrics and baseline comparison
- `experiments/` — experiment scripts and failure analysis
- `results/` — generated experiment results and Phase 3 handoff artifacts
- `tests/` — unit and integration test suites
- `docs/` — project documentation (see `docs/architecture.md` for full design details)

## LLM & Failure Analysis Capabilities (M2 Subsystem)

- **Feature-Aware Prompting**: Injects rich measured circuit metrics (2-qubit count, CNOT count, gate histograms, inverse pairs, rotation chains, parallelism ratio) with strict schema constraints.
- **Validation & Safe Fallback**: Validates pass selections (`P1`–`P6`), prevents duplicate or unknown passes, and falls back gracefully to a baseline pipeline on persistent failures.
- **Two-Flow Failure Analysis**:
  - *Empirical Transcript Analysis*: Categorizes failure modes across logged runs (`results/llm_transcripts.jsonl`), separates transport-level API exceptions from structural response defects, tracks retry recovery and fallback rates, and runs deterministic feature-grounded claim checks.
  - *Independent Validator Benchmark*: Benchmarks `llm.validator.parse_and_validate` against an independent known-invalid test corpus across all 10 structural defect categories to evaluate real detection capability.
- *Note*: Semantic claim checks use lightweight deterministic heuristics (checking factual contradictions against measured features). Project-wide formal explanation-consistency scoring remains owned by M3.

## Planned Passes

P1 — Redundant Gate Removal
P2 — Inverse Gate Cancellation
P3 — Rotation Gate Merging
P4 — Gate Pattern Simplification
P5 — Circuit Depth Reduction
P6 — Unnecessary Operation Removal

## Initial Goal

Compare a fixed/default optimization pipeline against an LLM-selected adaptive pass sequence using gate count, circuit depth, CNOT/two-qubit gates, runtime, and explanation consistency.

## Related Work

See `docs/architecture.md` for full references. Closest prior work: QuTuner, MQT Predictor, and Mills et al. (RL-based pass composition) — all require expensive offline training and produce no human-readable justification for pass choices. This project explores a zero-training, explanation-first alternative.
