"""Tests for the unified lossless qutrit pipeline (Plan-unified-60plus-qutrit).

[WHAT]
Verifies batched 2/4-qutrit SU(3), TAdd and Householder state prep against
PennyLane default.qutrit matrices at atol=1e-5, plus UnifiedQutritNet shape,
gradient and blank-input safety.

[WHY]
The unified pipeline replaces PyTensor tape dispatch with batched matrices;
numerical equivalence and non-vacuous gradients are the acceptance gate.
"""

import itertools
import unittest

import numpy as np
import pennylane as qml
import torch

ATOL = 1e-5


class UnifiedClusterTests(unittest.TestCase):
    def test_generalized_gates_match_default_qutrit(self):
        from quantum.qutrit_cluster_net import trz_matrix_k, unitaries_k

        phi = torch.tensor([0.37, 1.11])
        pl_phi = 0.37
        for n_wires in (2, 4):
            for wire in range(n_wires):
                for subspace in ([0, 1], [1, 2], [0, 2]):
                    for name, op in (
                        ("RX", qml.TRX(pl_phi, wires=wire, subspace=subspace)),
                        ("RY", qml.TRY(pl_phi, wires=wire, subspace=subspace)),
                        ("RZ", qml.TRZ(pl_phi, wires=wire, subspace=subspace)),
                    ):
                        matrices = unitaries_k(phi, wire, tuple(subspace), name, n_wires)
                        actual = (trz_matrix_k(phi, wire, subspace[0], subspace[1], n_wires)
                                  if name == "RZ" else matrices)[0].numpy()
                        expected = qml.matrix(op, wire_order=list(range(n_wires)))
                        self.assertTrue(np.allclose(actual, expected, atol=ATOL),
                                        f"{name} n={n_wires} wire={wire} sub={subspace}")

    def test_tadd_matrices_match_default_qutrit(self):
        from quantum.qutrit_cluster_net import tadd_matrix_k

        for n_wires in (2, 4):
            for control, target in itertools.combinations(range(n_wires), 2):
                actual = tadd_matrix_k(control, target, n_wires).numpy()
                expected = qml.matrix(qml.TAdd(wires=[control, target]), wire_order=list(range(n_wires)))
                self.assertTrue(np.allclose(actual, expected, atol=ATOL),
                                f"TAdd n={n_wires} wires=({control},{target})")

    def test_householder_k4_unitarity_and_fidelity(self):
        from quantum.qutrit_cluster_net import householder_state_prep_k

        torch.manual_seed(42)
        x = torch.rand(3, 81)
        x = x / x.norm(dim=1, keepdim=True)
        U = householder_state_prep_k(x)
        self.assertTrue(torch.allclose(U @ U.transpose(-1, -2).conj(),
                                       torch.eye(81, dtype=torch.complex64), atol=ATOL))
        fidelity = torch.abs(torch.einsum("bi,bi->b", U[:, :, 0], x.to(torch.complex64))) ** 2
        self.assertTrue(torch.all(fidelity > 0.9999), fidelity)

    def test_unified_forward_shapes_and_gradients(self):
        from quantum.qutrit_cluster_net import UnifiedQutritNet

        torch.manual_seed(7)
        model = UnifiedQutritNet(num_classes=10)
        images = torch.rand(8, 1, 28, 28)
        logits = model(images)
        self.assertEqual(tuple(logits.shape), (8, 10))
        loss = torch.nn.functional.cross_entropy(logits, torch.randint(0, 10, (8,)))
        loss += 0.3 * (1.0 - torch.nn.functional.cosine_similarity(
            logits, torch.nn.functional.one_hot(torch.randint(0, 10, (8,)), 10).float(), dim=1
        ).mean())
        loss.backward()
        self.assertTrue(torch.isfinite(model.local_cluster.q_weights.grad).all())
        self.assertGreater(model.local_cluster.q_weights.grad.abs().sum().item(), 0.0)

    def test_blank_input_is_nan_safe(self):
        from quantum.qutrit_cluster_net import UnifiedQutritNet

        model = UnifiedQutritNet(num_classes=10)
        out = model(torch.zeros(1, 1, 28, 28))
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(tuple(out.shape), (1, 10))


if __name__ == "__main__":
    unittest.main()
