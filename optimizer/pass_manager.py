"""Execute a validated sequence of optimization passes."""

import logging

logger = logging.getLogger(__name__)


class PassManager:
    def __init__(self, pass_registry):
        self.pass_registry = pass_registry
        self.executed = []
        self.failed = []

    def run(self, circuit, sequence):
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
            except Exception as exc:  # noqa: BLE001 - a failing pass must not crash the run
                logger.warning(
                    "Pass %s raised %s: %s -- skipping and continuing with "
                    "the rest of the sequence.",
                    pass_id,
                    type(exc).__name__,
                    exc,
                )
                self.failed.append((pass_id, str(exc)))
                continue

            self.executed.append(pass_id)

        return circuit

    def run_with_states(self, circuit, sequence):
        """Like run(), but returns per-pass before/after circuit snapshots
        instead of only the final circuit.

        Returns a list of dicts, one per pass attempted (including failed
        or unknown ones), each shaped like:
            {"pass_id": str, "before": QuantumCircuit, "after": QuantumCircuit,
             "succeeded": bool}

        A failing pass_fn may still mutate the caller's `circuit` object in
        place before raising, even though the recorded "before"/"after"
        snapshots for that step stay correct (each "before" is copied prior
        to calling pass_fn). Callers who need their original circuit object
        preserved across this call should pass in a copy.
        """
        self.executed = []
        self.failed = []
        steps = []

        for pass_id in sequence:
            # Explicit copies so a step's snapshot can't be mutated by a
            # later pass, regardless of whether pass_fn mutates in place.
            before = circuit.copy()
            pass_fn = self.pass_registry.get(pass_id)
            if pass_fn is None:
                message = f"pass ID {pass_id!r} not found in pass_registry"
                logger.warning("Skipping pass %s: %s", pass_id, message)
                self.failed.append((pass_id, message))
                steps.append(
                    {
                        "pass_id": pass_id,
                        "before": before,
                        "after": before.copy(),
                        "succeeded": False,
                    }
                )
                continue

            try:
                result = pass_fn(circuit)
            except Exception as exc:  # noqa: BLE001 - a failing pass must not crash the run
                logger.warning(
                    "Pass %s raised %s: %s -- skipping and continuing with "
                    "the rest of the sequence.",
                    pass_id,
                    type(exc).__name__,
                    exc,
                )
                self.failed.append((pass_id, str(exc)))
                steps.append(
                    {
                        "pass_id": pass_id,
                        "before": before,
                        "after": before.copy(),
                        "succeeded": False,
                    }
                )
                continue

            circuit = result
            self.executed.append(pass_id)
            steps.append(
                {
                    "pass_id": pass_id,
                    "before": before,
                    "after": circuit.copy(),
                    "succeeded": True,
                }
            )

        return steps
