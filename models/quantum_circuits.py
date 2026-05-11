"""
Quantum circuit definitions used throughout the Quantum-ViT-LLM model.

Each circuit is a 6-qubit PennyLane variational circuit with:
  - AngleEmbedding  : encodes classical inputs as rotation angles
  - StronglyEntanglingLayers : 2-layer entangling ansatz
  - PauliZ expectation values as output

All circuits use lightning.qubit for speed (falls back to default.qubit).
"""

import pennylane as qml
from pennylane import numpy as np


N_QUBITS = 6
N_LAYERS = 2


def _get_device():
    """Return the fastest available PennyLane device."""
    try:
        dev = qml.device("lightning.qubit", wires=1)
        return "lightning.qubit"
    except Exception:
        return "default.qubit"


BACKEND = _get_device()


def _make_circuit(device_name: str):
    """Create a device and its variational QNode."""
    dev = qml.device(device_name, wires=N_QUBITS)

    @qml.qnode(dev, interface="torch")
    def circuit(inputs, weights):
        qml.templates.AngleEmbedding(inputs, wires=range(N_QUBITS))
        qml.templates.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

    return circuit


# One device + QNode per module to avoid shared-state issues during backprop
attention_circuit = _make_circuit(BACKEND)
encoder_circuit   = _make_circuit(BACKEND)
fusion_circuit    = _make_circuit(BACKEND)
cross_circuit     = _make_circuit(BACKEND)
gate_circuit      = _make_circuit(BACKEND)
positional_circuit = _make_circuit(BACKEND)


WEIGHT_SHAPE = {"weights": (N_LAYERS, N_QUBITS, 3)}
