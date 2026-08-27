"""Prompt construction for the pass-selection LLM."""

PASS_CATALOGUE = {
    "P1": "Redundant Gate Removal",
    "P2": "Inverse Gate Cancellation",
    "P3": "Rotation Gate Merging",
    "P4": "Gate Pattern Simplification",
    "P5": "Circuit Depth Reduction",
    "P6": "Unnecessary Operation Removal",
}

def build_prompt(features):
    return f"""You are a quantum compiler pass-ordering planner.

Circuit features:
{features}

Available passes:
{PASS_CATALOGUE}

Select and order the most appropriate subset of passes.
Return a structured pass sequence and a concise reason for each decision.
Do not modify or rewrite the circuit directly.
"""
