"""Simple lossless 2-qutrit patch cluster.

[WHAT]
Householder-prepares a 9-pixel 3x3 patch into two qutrits (3^2 = 9 amplitudes),
applies batched 9x9 SU(3) rotations + TAdd, and exposes four Gell-Mann
expectations plus the preserved patch L2 norm.

[WHY]
A 3x3 patch exactly fills a 2-qutrit Hilbert space, so state preparation loses
no information. Keeping the norm preserves brightness that 1-bit binarisation
discards, while batched 9x9 matrices run in milliseconds on CPU.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LEVELS = 3
DIM = 9
EPS = 1e-7
LAMBDA8 = (1.0 / math.sqrt(3.0)) * torch.tensor([1.0, 1.0, -2.0], dtype=torch.float32)
LAMBDA3 = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float32)


def householder_state_prep(x: torch.Tensor) -> torch.Tensor:
    """[WHAT] Batched (B,9) -> (B,9,9) Householder unitary mapping |00> to x/||x||."""
    if x.dim() == 1:
        x = x.unsqueeze(0)
    real = torch.real(x).to(torch.float32)
    norm = torch.linalg.vector_norm(real, dim=1)
    eye = torch.eye(DIM, dtype=torch.complex64).expand(x.shape[0], DIM, DIM).clone()
    e0 = torch.zeros_like(real)
    e0[:, 0] = 1.0
    diff_norm = torch.linalg.vector_norm(real - e0, dim=1)
    safe = (norm < EPS) | (diff_norm < EPS)
    v = (real - e0) / diff_norm.clamp_min(EPS).unsqueeze(1)
    unitary = eye - 2.0 * torch.einsum("bi,bj->bij", v, v).to(torch.complex64)
    return torch.where(safe.view(-1, 1, 1), eye, unitary)


def _subspace_indices(wire: int, level: int, a: int, b: int) -> Tuple[int, int]:
    if wire == 0:
        return 3 * a + level, 3 * b + level
    return 3 * level + a, 3 * level + b


def _rotation_matrix(phi: torch.Tensor, wire: int, subspace: Tuple[int, int], kind: str) -> torch.Tensor:
    """Embed a 2x2 SU(3) subspace rotation into a batched 9x9 matrix."""
    a, b = subspace
    c = torch.cos(phi / 2.0).to(torch.complex64)
    s = torch.sin(phi / 2.0).to(torch.complex64)
    if kind == "RX":
        R = torch.stack([torch.stack([c, -1j * s], -1), torch.stack([-1j * s, c], -1)], -2)
    else:
        R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    M = torch.eye(DIM, dtype=torch.complex64).expand(phi.shape[0], DIM, DIM).clone()
    for level in range(LEVELS):
        idxs = _subspace_indices(wire, level, a, b)
        for i, idx in enumerate(idxs):
            for j, jdx in enumerate(idxs):
                M[:, idx, jdx] = R[:, i, j]
    return M


def _trz_matrix(phi: torch.Tensor, wire: int, a: int, b: int) -> torch.Tensor:
    """TRZ phases: exp(-i phi/2) on level a, exp(+i phi/2) on level b."""
    M = torch.eye(DIM, dtype=torch.complex64).expand(phi.shape[0], DIM, DIM).clone()
    for phase, level in ((torch.exp(-1j * phi / 2.0), a), (torch.exp(1j * phi / 2.0), b)):
        for offset in range(LEVELS):
            idx = _subspace_indices(wire, offset, level, level)[0]
            M[:, idx, idx] = phase
    return M


TADD_MATRIX = torch.zeros(DIM, DIM, dtype=torch.complex64)
for _a in range(LEVELS):
    for _b in range(LEVELS):
        TADD_MATRIX[3 * _a + ((_a + _b) % LEVELS), 3 * _a + _b] = 1.0


def _expectations(state: torch.Tensor) -> torch.Tensor:
    """Return <lambda3>, <lambda8> for each of the two qutrits."""
    probs = torch.abs(state) ** 2
    p0 = torch.stack([probs[:, 3 * a:3 * a + 3].sum(1) for a in range(LEVELS)], 1)
    p1 = torch.stack([probs[:, a::3].sum(1) for a in range(LEVELS)], 1)
    return torch.stack([(p0 * LAMBDA3).sum(1), (p0 * LAMBDA8).sum(1),
                        (p1 * LAMBDA3).sum(1), (p1 * LAMBDA8).sum(1)], 1).real


def cluster_features(patches: torch.Tensor, norms: torch.Tensor, weights: torch.Tensor,
                     n_layers: int = 2) -> torch.Tensor:
    """[WHAT] (B,9) patches + (B,) norms -> (B,5) quantum features."""
    U = householder_state_prep(patches)
    state = U[:, :, 0].unsqueeze(-1)
    B = patches.shape[0]
    tadd = TADD_MATRIX.unsqueeze(0).expand(B, DIM, DIM)
    for layer in range(n_layers):
        for wire in range(2):
            for gate, subspace, idx in (("RX", (0, 1), 0), ("RY", (1, 2), 1), ("RZ", (0, 2), 2)):
                phi = weights[layer, wire, idx].expand(B)
                M = (_trz_matrix(phi, wire, *subspace) if gate == "RZ"
                     else _rotation_matrix(phi, wire, subspace, gate))
                state = torch.bmm(M, state)
        state = torch.bmm(tadd, state)
    return torch.cat([_expectations(state.squeeze(-1)), norms.unsqueeze(1)], 1)


class QutritSimpleCluster(nn.Module):
    """Two-qutrit cluster classifier for a single 9-pixel patch."""

    def __init__(self, num_classes: int = 10, n_layers: int = 2):
        super().__init__()
        self.n_layers = n_layers
        self.q_weights = nn.Parameter(torch.empty(n_layers, 2, 3).uniform_(-math.pi, math.pi))
        self.head = nn.Linear(5, num_classes)

    def forward(self, patches: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
        return self.head(cluster_features(patches, norms, self.q_weights, self.n_layers))


class QutritSimpleNet(nn.Module):
    """9 non-overlapping 3x3 patch clusters -> 45-dim readout -> class logits."""

    def __init__(self, num_classes: int = 10, n_layers: int = 2, n_patches: int = 9):
        super().__init__()
        self.n_layers = n_layers
        self.n_patches = n_patches
        self.q_weights = nn.Parameter(torch.empty(n_layers, 2, 3).uniform_(-math.pi, math.pi))
        self.head = nn.Linear(n_patches * 5, num_classes)

    def patch_tensor(self, images: torch.Tensor) -> torch.Tensor:
        """[WHAT] (B,1,28,28) -> (B*9,9): 3x3 grid of 9x9 blocks averaged to 3x3 patches."""
        B = images.shape[0]
        resized = F.interpolate(images, size=(27, 27), mode="bilinear", align_corners=False)
        # 3x3 grid of 9x9 blocks, each block averaged down to a 3x3 patch.
        blocks = resized.reshape(B, 1, 3, 9, 3, 9).permute(0, 2, 4, 1, 3, 5).reshape(B * 9, 1, 9, 9)
        return F.adaptive_avg_pool2d(blocks, 3).reshape(B * 9, 9)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        patches = self.patch_tensor(images)
        feats = cluster_features(patches, patches.norm(dim=1), self.q_weights, self.n_layers)
        return self.head(feats.reshape(images.shape[0], self.n_patches * 5))


def cosine_margin(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """[WHAT] 1 - mean cosine similarity between logits and the true-class one-hot."""
    one_hot = F.one_hot(targets, num_classes=logits.shape[1]).to(logits.dtype)
    return 1.0 - F.cosine_similarity(logits, one_hot, dim=1).mean()
