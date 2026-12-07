# LLM-Guided Quantum Optimization Pass Selector

Quantum compilers usually apply one fixed sequence of optimization passes to every circuit, but the choice and order of passes changes the result, and no single sequence is best for all circuits (the phase-ordering problem).

This project asks whether a pretrained language model, given ten structural features of a circuit and a catalogue of six passes, can choose and order the passes and say why, with no training or fine-tuning. The design rule is: **the LLM is the planner and the compiler is the executor.** The model never reads or writes circuit text. A validator checks its answer, Qiskit's transpiler passes do every transformation, and `Operator.equiv()` confirms the optimized circuit still computes the same thing. Each stated reason is then scored against what the pass measurably did (explanation consistency).

Built for the Compiler Design Lab (BCSE307P) project at VIT. Supervisor: Prof. Muthunagai S U.

## Pipeline

```
OpenQASM 2.0 file
  -> Qiskit loads it into a QuantumCircuit (the IR)
  -> analyzer/        ten structural features
  -> llm/             Gemini picks and orders passes, one reason each
  -> llm/validator    rejects malformed output; one retry, then fixed-order fallback
  -> optimizer/       runs the sequence, records before/after states
  -> passes/          six pass wrappers around Qiskit transpiler passes
  -> evaluation/      equivalence check, metrics, baseline comparison, explanation-consistency score
```

The six passes: P1 Redundant Gate Removal, P2 Inverse Gate Cancellation, P3 Rotation Gate Merging, P4 Gate Pattern Simplification, P5 Circuit Depth Reduction, P6 Unnecessary Operation Removal.

## Setup

Requires Python 3.13. Developed on Qiskit 2.5.2 and `google-genai` 2.25.0.

```
pip install -r requirements.txt
cp .env.example .env     # then put your key in .env
```

`.env` needs `GEMINI_API_KEY` (from Google AI Studio). `GEMINI_MODEL` is optional and defaults to `gemini-3.5-flash-lite`, the model used throughout the project. The free tier is enough for the examples. `.env` is gitignored, so your key is never committed.

## Run

```
python main.py input/example.qasm
```

This prints the features, the model's sequence and reasons, the comparison against the fixed baseline (P1 to P6 in order), and the consistency scores, and saves `results/<circuit>_comparison.json`. Circuits are in `input/`: `example.qasm`, `redundant_12q.qasm` and `qft_10q.qasm`.

If the model call fails twice, the run falls back to the fixed order, is marked `baseline_fallback`, and is not scored as a model run.

## Optional web viewer

A local Streamlit viewer over the same code. It is not part of the pipeline and listens on 127.0.0.1 only.

```
pip install -r webapp/requirements.txt
python -m webapp
```

The Run tab runs one circuit (results are not saved); the History tab shows saved files from `results/` and makes no API calls. A fallback run shows a banner and "not scored".

## Tests

```
pytest -q                # 205 tests (165 pipeline + 40 web viewer), about 2 minutes
pytest --ignore=webapp   # 165 pipeline tests, no Streamlit needed
```

## Results in brief

| Circuit | Model's plan | Fixed baseline | Outcome |
|---|---|---|---|
| `example` | 7 to 2 gates, depth 5 to 2 | same | Tie, both reasons consistent (1.00) |
| `redundant_12q` | 137 to 49 gates, depth 42 to 34, 26 CNOTs | 45 gates, 22 CNOTs | Baseline better; the gap is P4, which the model did not choose |
| `qft_10q` | P5 only, no effect (NO_OP) | depth rose 72 to 88 | Model avoided the increase but did not improve the circuit |

All optimized circuits were reported equivalent to the original. Repeated queries at temperature 0 gave the same pass sequence in 5 of 5 calls on the small circuit and 8 of 8 successful calls on the 12-qubit circuit; the wording of the reasons still varies between runs.

## Limitations

- Three circuits and one model: this shows the architecture works, not that the planner beats a fixed pipeline.
- The explanation scorer is a transparent keyword-and-feature heuristic. It has no negation handling, its phrase list is narrow, and a cited feature earns credit for any pass. The same plan scored 0.50 and 1.00 on two runs of `redundant_12q` because the wording differed.
- The equivalence check builds a full unitary, so it is practical only up to about 12 qubits and cannot check circuits with measurement.
- The free-tier Gemini API sometimes returns 503/429 errors; the fallback keeps the pipeline finishing, but the model contributes nothing to those runs.

## Project structure

- `input/`: OpenQASM circuits
- `parser/`: Qiskit-native QASM loading
- `analyzer/`: ten-feature extraction
- `passes/`: the six pass wrappers
- `llm/`: prompt, Gemini client, validator, call logger
- `optimizer/`: pass manager and equivalence checking
- `evaluation/`: baseline, metrics, explanation-consistency scorer
- `experiments/`: failure analysis and determinism experiments
- `webapp/`: optional local viewer
- `results/`: saved comparison and experiment files
- `tests/`: pipeline tests
- `docs/`: `architecture.md` (full design) and per-module reference notes

## Related work

Closest prior work: MQT Predictor, QuTuner and RL-based pass composition (Mills et al.). They rely on trained models or large offline datasets; this project is a zero-training alternative with its planner's reasons checked against measured effects. See `docs/architecture.md` for references.

## Team

Aridhya Jain, M Navaneeth, Pooja Iykkarath Santhosh.
