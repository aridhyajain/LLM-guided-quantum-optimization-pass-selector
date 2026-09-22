Relationship With M1 and M2
M1 → Quantum & Passes

M1 provides:

Original circuits
Optimized circuits
Selected optimization passes
Circuit correctness/equivalence results
Circuit metrics where applicable
M2 → LLM

M2 provides:

LLM-selected pass order
LLM-generated explanations
LLM responses
Safety/validation information
M3 → Research & Evaluation

M3 takes these outputs and:

M1 + M2 outputs
       ↓
   M3 Evaluation
       ↓
Benchmarking
       ↓
Performance Metrics
       ↓
Graphs
       ↓
Explanation Validation
       ↓
Explanation Score
       ↓
Final Research Results
Main Contribution

The key contribution of M3 is not simply measuring whether the quantum circuit becomes smaller.

M3 evaluates whether the reasoning provided by the LLM is actually grounded in the quantum circuit.

Therefore, the project evaluates two separate aspects:

Optimization Performance

Did the LLM-guided pass ordering improve the circuit?

Explanation Quality

Can the LLM correctly explain why those optimization passes were selected?

This supports the project's goal of creating a lightweight and interpretable alternative to heavily trained optimization approaches.

Success Criteria

The M3 component will be considered successful if it can:

Evaluate at least 30–50 circuits in Phase 2.
Automatically calculate optimization metrics.
Compare multiple optimization approaches.
Generate reproducible performance results.
Detect incorrect or unsupported LLM claims.
Assign quantitative scores to LLM explanations.
Analyze common LLM explanation errors.
Present the final results using tables and graphs.
Status

Phase 1: In development
Phase 2: Planned
Phase 3: Planned