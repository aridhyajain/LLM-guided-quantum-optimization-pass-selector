"""Execute a validated sequence of optimization passes."""

import logging

logger = logging.getLogger(__name__)


class PassManager:
    def __init__(self, pass_registry):
        self.pass_registry = pass_registry
        self.executed = []
        self.failed = []

    def run(self, circuit, sequence):
        """Run all passes and return the final optimized circuit."""
        self.executed = []
        self.failed = []

        for pass_id in sequence:
            pass_fn = self.pass_registry.get(pass_id)

            if pass_fn is None:
                message = f"pass ID {pass_id!r} not found in pass_registry"
                logger.warning("Skipping pass %s: %s", pass_id, message)
                self.failed.append((pass_id, message))
                continue

            try:
                circuit = pass_fn(circuit)
            except Exception as exc:
                logger.warning(
                    "Pass %s raised %s: %s -- skipping and continuing.",
                    pass_id,
                    type(exc).__name__,
                    exc,
                )
                self.failed.append((pass_id, str(exc)))
                continue

            self.executed.append(pass_id)

        return circuit

    def run_with_states(self, circuit, sequence):
        """
        Run optimization passes while recording the circuit
        before and after every successfully executed pass.

        Returns:
            list of dictionaries containing:
                pass_id: ID of the pass
                before: circuit before the pass
                after: circuit after the pass
        """
        self.executed = []
        self.failed = []

        states = []
        current_circuit = circuit

        for pass_id in sequence:
            pass_fn = self.pass_registry.get(pass_id)

            if pass_fn is None:
                message = f"pass ID {pass_id!r} not found in pass_registry"
                logger.warning("Skipping pass %s: %s", pass_id, message)
                self.failed.append((pass_id, message))
                continue

            before = current_circuit.copy()

            try:
                current_circuit = pass_fn(current_circuit)
            except Exception as exc:
                logger.warning(
                    "Pass %s raised %s: %s -- skipping and continuing.",
                    pass_id,
                    type(exc).__name__,
                    exc,
                )
                self.failed.append((pass_id, str(exc)))
                continue

            after = current_circuit.copy()

            self.executed.append(pass_id)

            states.append({
                "pass_id": pass_id,
                "before": before,
                "after": after,
            })

        return states