"""
=============================================================================
Designed and Engineered by: Yuvanesh KS (Alias: North-Abyss)
GitHub: https://github.com/North-Abyss
License: CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike)

Qutrit (d=3) Variational Quantum Classifier with THadamard initialization,
non-diagonal SU(3) data re-uploading, and native TAdd ring entanglement.
=============================================================================
"""
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from .circuit_utils import get_observable, ring_entangle


class QutritClassifier(nn.Module):
    """Batched 3-level Qutrit VQC supporting binary and multi-class classification."""

    def __init__(
        self,
        n_wires: int = 8,
        n_layers: int = 3,
        num_classes: int = 2,
        input_scale: float = 2.0 * np.pi / 3.0,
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
        self.dev = qml.device("default.qutrit", wires=self.n_wires)

        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def qutrit_circuit(inputs, weights):
            for layer in range(self.n_layers):
                for wire in range(self.n_wires):
                    # Put |0> into uniform qutrit superposition before phase/rotation encoding
                    if layer == 0:
                        qml.THadamard(wires=wire)
                    angle = inputs[..., wire] * self.input_scale
                    qml.TRX(angle, wires=wire, subspace=[0, 1])
                    qml.TRY(angle, wires=wire, subspace=[1, 2])
                    qml.TRZ(angle, wires=wire, subspace=[0, 2])

                for wire in range(self.n_wires):
                    qml.TRX(weights[layer, wire, 0], wires=wire, subspace=[0, 1])
                    qml.TRY(weights[layer, wire, 1], wires=wire, subspace=[1, 2])
                    qml.TRZ(weights[layer, wire, 2], wires=wire, subspace=[0, 2])

                ring_entangle(self.n_wires)

            if self.num_classes == 2:
                return [qml.expval(get_observable(w, index=3)) for w in range(self.n_wires)]

            # Multi-class: pair diagonal Gell-Mann lambda_3 and lambda_8 observables
            obs = []
            for idx in (3, 8):
                for w in range(self.n_wires):
                    obs.append(qml.expval(get_observable(w, index=idx)))
                    if len(obs) == self.num_classes:
                        return obs
            return obs

        self.qnode = qutrit_circuit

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
