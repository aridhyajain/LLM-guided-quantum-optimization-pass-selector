"""Execute a validated sequence of optimization passes."""

class PassManager:
    def __init__(self, pass_registry):
        self.pass_registry = pass_registry

    def run(self, circuit, sequence):
        for pass_id in sequence:
            circuit = self.pass_registry[pass_id](circuit)
        return circuit
