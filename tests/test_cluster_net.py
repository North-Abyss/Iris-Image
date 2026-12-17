"""Numerical equivalence and fail-safe tests for the simple 2-qutrit cluster.

[WHAT]
Compares the batched 9x9 Householder/SU(3)/TAdd matrices against PennyLane's
default.qutrit operator matrices (atol=1e-5), and checks blank-input NaN safety
plus non-zero backprop gradients.

[WHY]
A lossless cluster is only valid if its PyTorch execution is numerically
identical to the qutrit simulator it replaces.
"""

import unittest

import numpy as np
import pennylane as qml
import torch

from quantum.qutrit_simple_cluster import (
    DIM,
    QutritSimpleCluster,
    _rotation_matrix,
    _trz_matrix,
    householder_state_prep,
)

ATOL = 1e-5


class ClusterNetTests(unittest.TestCase):
    def test_householder_unitarity_and_state_fidelity(self):
        torch.manual_seed(42)
        x = torch.rand(4, DIM)
        x = x / x.norm(dim=1, keepdim=True)
        U = householder_state_prep(x)
        self.assertTrue(torch.allclose(
            U @ U.transpose(-1, -2).conj(), torch.eye(DIM, dtype=torch.complex64), atol=ATOL
        ))
        target = x.to(torch.complex64)
        fidelity = torch.abs(torch.einsum("bi,bi->b", U[:, :, 0], target)) ** 2
        self.assertTrue(torch.all(fidelity > 0.9999), fidelity)

    def test_gate_matrices_match_default_qutrit(self):
        phi = torch.tensor([0.37, 1.11])
        pl_phi = 0.37
        for wire, subspace in ((0, [0, 1]), (1, [0, 1]), (0, [1, 2]), (1, [1, 2]), (0, [0, 2])):
            for name, op in (
                ("RX", qml.TRX(pl_phi, wires=wire, subspace=subspace)),
                ("RY", qml.TRY(pl_phi, wires=wire, subspace=subspace)),
                ("RZ", qml.TRZ(pl_phi, wires=wire, subspace=subspace)),
            ):
                if name == "RZ":
                    actual = _trz_matrix(phi, wire, *subspace)[0].numpy()
                else:
                    actual = _rotation_matrix(phi, wire, tuple(subspace), name)[0].numpy()
                expected = qml.matrix(op, wire_order=[0, 1])
                self.assertTrue(np.allclose(actual, expected, atol=ATOL), f"{name} wire={wire} sub={subspace}")

    def test_blank_input_is_nan_safe(self):
        U = householder_state_prep(torch.zeros(1, DIM))
        self.assertTrue(torch.isfinite(U).all())
        self.assertTrue(torch.allclose(U[0], torch.eye(DIM, dtype=torch.complex64)))
        model = QutritSimpleCluster(num_classes=10)
        out = model(torch.zeros(1, DIM), torch.zeros(1))
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(tuple(out.shape), (1, 10))

    def test_nonzero_gradients(self):
        torch.manual_seed(7)
        model = QutritSimpleCluster(num_classes=10)
        patches = torch.rand(8, DIM)
        norms = patches.norm(dim=1)
        logits = model(patches, norms)
        targets = torch.randint(0, 10, (8,))
        loss = torch.nn.functional.cross_entropy(logits, targets) + 0.3 * (
            1.0 - torch.nn.functional.cosine_similarity(logits, torch.nn.functional.one_hot(targets, 10).float()).mean()
        )
        loss.backward()
        self.assertTrue(torch.isfinite(model.q_weights.grad).all())
        self.assertGreater(model.q_weights.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
