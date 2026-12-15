"""
Matched Qubit (d=2) Variational Quantum Classifier baseline.
Uses identical wire count, layer depth, variational parameter budget (72 weights),
superposition initialization, data re-uploading, and observable readout budget.
"""
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from .circuit_utils import qubit_ring_entangle


class QubitClassifier(nn.Module):
    """Batched 2-level Qubit VQC baseline matched to QutritClassifier."""

    def __init__(
        self,
        n_wires: int = 8,
        n_layers: int = 3,
        num_classes: int = 2,
        input_scale: float = np.pi,
        logit_scale: float = 3.0,
    ):
        super().__init__()
        self.n_wires = n_wires
        self.n_layers = n_layers
        self.num_classes = num_classes
        self.input_scale = input_scale
        self.logit_scale = logit_scale

        weight_shape = (n_layers, n_wires, 3)
        self.q_weights = nn.Parameter(torch.empty(weight_shape).uniform_(-np.pi, np.pi))
        self.dev = qml.device("default.qubit", wires=self.n_wires)

        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def qubit_circuit(inputs, weights):
            for layer in range(self.n_layers):
                for wire in range(self.n_wires):
                    if layer == 0:
                        qml.Hadamard(wires=wire)
                    angle = inputs[..., wire] * self.input_scale
                    qml.RX(angle, wires=wire)
                    qml.RY(angle, wires=wire)
                    qml.RZ(angle, wires=wire)

                for wire in range(self.n_wires):
                    qml.RX(weights[layer, wire, 0], wires=wire)
                    qml.RY(weights[layer, wire, 1], wires=wire)
                    qml.RZ(weights[layer, wire, 2], wires=wire)

                qubit_ring_entangle(self.n_wires)

            if self.num_classes == 2:
                return [qml.expval(qml.PauliZ(w)) for w in range(self.n_wires)]

            obs = []
            for pauli in (qml.PauliZ, qml.PauliX):
                for w in range(self.n_wires):
                    obs.append(qml.expval(pauli(w)))
                    if len(obs) == self.num_classes:
                        return obs
            return obs

        self.qnode = qubit_circuit

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw classification logits for a batch of inputs (B, n_wires)."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        expvals = torch.stack(self.qnode(x, self.q_weights), dim=-1).to(torch.float32)
        if self.num_classes == 2:
            return torch.sum(expvals, dim=1)
        return expvals * self.logit_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class probabilities: (B,) for binary or (B, num_classes) for multi-class."""
        logits = self.forward_logits(x)
        if self.num_classes == 2:
            return torch.sigmoid(logits)
        return torch.softmax(logits, dim=-1)
