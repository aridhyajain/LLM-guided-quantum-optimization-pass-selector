"""Prompt construction for the feature-aware pass-selection LLM."""

import json

PASS_CATALOGUE = {
    "P1": "Redundant Gate Removal",
    "P2": "Inverse Gate Cancellation",
    "P3": "Rotation Gate Merging",
    "P4": "Gate Pattern Simplification",
    "P5": "Circuit Depth Reduction",
    "P6": "Unnecessary Operation Removal",
}

SYSTEM_PROMPT = (
    "You are an expert quantum compiler pass-ordering planner. "
    "Your task is to analyze measured quantum circuit features, evaluate optimization evidence, "
    "select the most effective subset and sequence of optimization passes from the available catalogue, "
    "and provide concise, evidence-based reasoning for each choice. "
    "You must return ONLY a structured JSON object adhering strictly to the required schema. "
    "Do not modify or rewrite quantum circuits directly, and do not invent passes or circuit properties."
)


def build_prompt(features: dict) -> str:
    """Build a feature-aware prompt instructing the LLM to select and order optimization passes.

    Parameters
    ----------
    features : dict
        A dictionary of circuit features extracted by the analyzer (e.g., qubits,
        gate_count, circuit_depth, two_qubit_gate_count, cnot_count, gate_type_histogram,
        adjacent_inverse_pair_count, consecutive_rotation_count, parallelism_ratio,
        max_same_qubit_pair_block_length).

    Returns
    -------
    str
        The formatted prompt string containing measured features, feature interpretations,
        pass catalogue, task instructions, output schema, and constraint rules.
    """
    formatted_features = json.dumps(features, indent=2)
    formatted_catalogue = json.dumps(PASS_CATALOGUE, indent=2)

    return f"""### INPUT: MEASURED CIRCUIT FEATURES
{formatted_features}

### FEATURE DEFINITIONS & COMPILER EVIDENCE
- "qubits", "gate_count", "circuit_depth": Basic structural size and critical path depth.
- "two_qubit_gate_count" / "cnot_count": Entangling gate workload across multiple qubits.
- "gate_type_histogram": Exact frequency distribution of gate operations in the circuit.
- "adjacent_inverse_pair_count": Number of adjacent cancellable inverse gate pairs (e.g., H-H, X-X, CX-CX, RZ(theta)/RZ(-theta)) on the same qubit(s). This provides direct evidence for P2 (Inverse Gate Cancellation).
- "consecutive_rotation_count": Number of adjacent 1-qubit rotation gates on the same qubit wire (e.g., RZ, RX, RY). This provides direct evidence for P3 (Rotation Gate Merging).
- "parallelism_ratio": Average number of operations per circuit depth layer (gate_count / circuit_depth). Higher values generally indicate denser parallel layers across the circuit. This is a general structural feature and should not by itself be treated as evidence that P5 is appropriate.
- "max_same_qubit_pair_block_length": Maximum length of a contiguous run of operations confined to the same pair of qubits and containing at least one two-qubit operation. Larger values indicate a stronger structural opportunity for P5 (Circuit Depth Reduction)'s block collection, consolidation, and re-synthesis mechanism.

### AVAILABLE OPTIMIZATION PASSES
{formatted_catalogue}

### TASK
Analyze the provided measured circuit features and determine the optimal sequence of optimization passes to apply.
Select an appropriate subset of passes and specify the execution order.
Provide a concise, factual reason for every selected pass based strictly on the supplied circuit features and evidence.

### OUTPUT FORMAT (JSON ONLY)
You must respond with ONLY a valid JSON object matching the following structure:
{{
  "sequence": ["P2", "P3", "P1"],
  "reasoning": {{
    "P2": "Reason for selecting P2 based on supplied circuit features.",
    "P3": "Reason for selecting P3 based on supplied circuit features.",
    "P1": "Reason for selecting P1 based on supplied circuit features."
  }}
}}

### RULES & CONSTRAINTS
1. Return ONLY valid JSON. Do not include introductory text, conversational commentary, or markdown formatting outside the JSON.
2. The "sequence" field must be a non-empty list of pass IDs from the available catalogue ({", ".join(PASS_CATALOGUE.keys())}).
3. Do not include duplicate pass IDs in the sequence.
4. The "reasoning" field must be an object with an explanatory text entry for every pass ID present in "sequence".
5. Use ONLY the supplied circuit information; do not assume, exaggerate, or invent unlisted circuit characteristics (e.g., do not claim 10 inverse pairs exist if the measured count is 2).
6. Do not invent new pass IDs outside the catalogue.
7. Do not modify or rewrite the circuit directly.
"""
