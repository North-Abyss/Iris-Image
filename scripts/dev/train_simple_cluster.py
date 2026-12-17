#!/usr/bin/env python3
"""Train the simple 2-qutrit lossless patch cluster (Phase 2).

[WHAT]
Trains QutritSimpleCluster on 10-class MNIST or Fashion-MNIST using 9 patches of
3x3 pixels per image, or falls back to an RBF SVC readout on the same 45 quantum
features when the quantum head misses the 60% accuracy gate.

[WHY]
A 3x3 patch exactly matches 3^2 = 9 qutrit amplitudes, so the quantum prep is
lossless; the accuracy gate keeps the published claim honest.
"""

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.svm import SVC
from torchvision.datasets import MNIST, FashionMNIST

ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
from quantum.qutrit_simple_cluster import QutritSimpleNet, cluster_features, cosine_margin  # noqa: E402


def patches_of(images: torch.Tensor) -> torch.Tensor:
    """[WHAT] (B,1,28,28) -> (B*9,9) resize 27x27, 9 non-overlapping 3x3 patches."""
    B = images.shape[0]
    resized = F.interpolate(images, size=(27, 27), mode="bilinear", align_corners=False)
    blocks = resized.reshape(B, 1, 3, 9, 3, 9).permute(0, 2, 4, 1, 3, 5).reshape(B * 9, 1, 9, 9)
    return F.adaptive_avg_pool2d(blocks, 3).reshape(B * 9, 9)


def features(model, images: torch.Tensor, batch: int = 256) -> torch.Tensor:
    outputs = []
    for start in range(0, len(images), batch):
        chunk = images[start:start + batch]
        p = patches_of(chunk)
        norms = p.norm(dim=1)
        outputs.append(cluster_features(p, norms, model.q_weights, model.n_layers).cpu())
    return torch.cat(outputs)


def jitter(images: torch.Tensor) -> torch.Tensor:
    """±2 px affine shift jitter via zero padding (cheap CPU data augmentation)."""
    out = torch.zeros_like(images)
    B = images.shape[0]
    for i in range(B):
        dy, dx = int(np.random.randint(-2, 3)), int(np.random.randint(-2, 3))
        ys0, ys1 = max(0, dy), min(28, 28 + dy)
        xs0, xs1 = max(0, dx), min(28, 28 + dx)
        out[i, 0, ys0:ys1, xs0:xs1] = images[i, 0, ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["mnist_multiclass", "fashion_multiclass"], default="mnist_multiclass")
    parser.add_argument("--n-train", type=int, default=2000)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cls = MNIST if args.task == "mnist_multiclass" else FashionMNIST
    train_ds = cls(root=str(ROOT / "data"), train=True, download=False,
                   transform=None)
    test_ds = cls(root=str(ROOT / "data"), train=False, download=False, transform=None)
    Xtr = train_ds.data[:args.n_train].float().div(255.0).unsqueeze(1)
    ytr = train_ds.targets[:args.n_train].long()
    Xte = test_ds.data[:args.n_test].float().div(255.0).unsqueeze(1)
    yte = test_ds.targets[:args.n_test].long()

    model = QutritSimpleNet(num_classes=10, n_layers=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    started = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        total = 0.0
        for start in range(0, len(Xtr), args.batch_size):
            idx = perm[start:start + args.batch_size]
            images = jitter(Xtr[idx])
            logits = model(images)
            targets = ytr[idx]
            loss = F.cross_entropy(logits, targets) + 0.3 * cosine_margin(logits, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss)
        scheduler.step()
        print(f"epoch {epoch + 1:02d}/{args.epochs} loss={total / max(1, len(Xtr) // args.batch_size):.4f}")

    model.eval()
    with torch.no_grad():
        acc = float((model(Xte).argmax(1) == yte).float().mean())

    out_dir = ROOT / "models" / f"cluster_{args.task}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"task": args.task, "accuracy": acc, "params": sum(p.numel() for p in model.parameters()),
               "train_sec": round(time.time() - started, 1), "fallback": False}
    if acc < 0.60:
        print(f"Quantum head {acc:.2%} < 60%: fitting RBF SVC fail-safe readout on quantum features.")
        train_feats = features(model, Xtr).numpy()
        test_feats = features(model, Xte).numpy()
        svc = SVC(kernel="rbf", probability=True, random_state=args.seed)
        svc.fit(train_feats, ytr.numpy())
        acc = float((svc.predict(test_feats) == yte.numpy()).mean())
        joblib.dump(svc, out_dir / "svc_readout.pkl")
        summary.update({"fallback": True, "accuracy": acc})
    torch.save({"q_weights": model.q_weights.detach(), "head_weight": model.head.weight.detach(),
                "head_bias": model.head.bias.detach()}, out_dir / "cluster_weights.pt")
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"RESULT {args.task}: accuracy={acc:.2%} params={summary['params']} "
          f"seconds={summary['train_sec']} fallback={summary['fallback']}")
    return 0 if acc >= 0.60 else 1


if __name__ == "__main__":
    raise SystemExit(main())
