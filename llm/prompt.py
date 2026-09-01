"""Prompt construction for the pass-selection LLM."""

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
    "Your task is to analyze quantum circuit features, select the most effective subset and sequence "
    "of optimization passes from the available catalogue, and provide concise reasoning for each choice. "
    "You must return ONLY a structured JSON object adhering strictly to the required schema. "
    "Do not modify or rewrite quantum circuits directly, and do not invent passes or circuit properties."
)


def build_prompt(features: dict) -> str:
    """Build a structured prompt instructing the LLM to select and order optimization passes.

    Parameters
    ----------
    features : dict
        A dictionary of circuit features extracted by the analyzer (e.g., qubits,
        gate_count, circuit_depth, CNOT count, histograms, etc.).

    Returns
    -------
    str
        The formatted prompt string containing input features, pass catalogue, task
        instructions, output schema, and constraint rules.
    """
    formatted_features = json.dumps(features, indent=2)
    formatted_catalogue = json.dumps(PASS_CATALOGUE, indent=2)

    return f"""### INPUT: CIRCUIT FEATURES
{formatted_features}

### AVAILABLE OPTIMIZATION PASSES
{formatted_catalogue}

### TASK
Analyze the provided quantum circuit features and determine the optimal sequence of optimization passes to apply.
Select an appropriate subset of passes and specify the execution order.
Provide a concise, factual reason for every selected pass based strictly on the supplied circuit features.

### OUTPUT FORMAT (JSON ONLY)
You must respond with ONLY a valid JSON object matching the following structure:
{{
  "sequence": ["P2", "P3", "P1"],
  "reasoning": {{
    "P2": "Reason for selecting P2 based on circuit features.",
    "P3": "Reason for selecting P3 based on circuit features.",
    "P1": "Reason for selecting P1 based on circuit features."
  }}
}}

### RULES & CONSTRAINTS
1. Return ONLY valid JSON. Do not include introductory text, conversational commentary, or markdown formatting outside the JSON.
2. The "sequence" field must be a non-empty list of pass IDs from the available catalogue ({", ".join(PASS_CATALOGUE.keys())}).
3. Do not include duplicate pass IDs in the sequence.
4. The "reasoning" field must be an object with an explanatory text entry for every pass ID present in "sequence".
5. Use ONLY the supplied circuit information; do not assume or invent unlisted circuit characteristics.
6. Do not invent new pass IDs outside the catalogue.
7. Do not modify or rewrite the circuit directly.
"""
