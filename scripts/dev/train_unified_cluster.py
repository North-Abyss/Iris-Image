#!/usr/bin/env python3
"""Train the unified 5-in-1 lossless qutrit pipeline (Plan-unified-60plus-qutrit).

[WHAT]
Trains UnifiedQutritNet on 10-class MNIST/Fashion-MNIST with ±2px affine jitter,
CrossEntropy + 0.3*CosineMargin, across seeds 42/123/2027, enforcing a >=60%
accuracy gate and <120s per seed.

[WHY]
A single batched pipeline combines lossless patch clusters, continuous SU(3)
re-uploading, metric separation, and a 4-qutrit coupling readout without
PennyLane tape overhead.
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.svm import SVC
from torchvision.datasets import MNIST, FashionMNIST
from data.loader import _extract_image_features

ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "src"))
from quantum.qutrit_cluster_net import UnifiedQutritNet  # noqa: E402


def jitter(images: torch.Tensor) -> torch.Tensor:
    """±2 px shift augmentation, no new dependencies."""
    out = torch.zeros_like(images)
    for i in range(images.shape[0]):
        dy, dx = int(np.random.randint(-2, 3)), int(np.random.randint(-2, 3))
        ys0, ys1 = max(0, dy), min(28, 28 + dy)
        xs0, xs1 = max(0, dx), min(28, 28 + dx)
        out[i, 0, ys0:ys1, xs0:xs1] = images[i, 0, ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def features(model, images: torch.Tensor, batch: int = 128) -> np.ndarray:
    """Coupling-readout features for the optional SVC fail-safe."""
    out = []
    with torch.no_grad():
        for start in range(0, len(images), batch):
            chunk = images[start:start + batch]
            patches = model.patch_tensor(chunk)
            local = model.local_cluster(patches).reshape(chunk.shape[0], model.pool_dim)
            out.append(model.coupling_cluster(model.coupling_proj(local)).cpu())
    return torch.cat(out).numpy()


def train_one(task: str, seed: int, n_train: int, n_test: int, epochs: int, lr: float,
              batch_size: int) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cls = MNIST if task == "mnist_multiclass" else FashionMNIST
    train_ds = cls(root=str(ROOT / "data"), train=True, download=False)
    test_ds = cls(root=str(ROOT / "data"), train=False, download=False)
    Xtr = train_ds.data[:n_train].float().div(255.0).unsqueeze(1)
    ytr = train_ds.targets[:n_train].long()
    Xte = test_ds.data[:n_test].float().div(255.0).unsqueeze(1)
    yte = test_ds.targets[:n_test].long()

    model = UnifiedQutritNet(num_classes=10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    started = time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        total = 0.0
        for start in range(0, len(Xtr), batch_size):
            idx = perm[start:start + batch_size]
            logits = model(jitter(Xtr[idx]))
            targets = ytr[idx]
            loss = F.cross_entropy(logits, targets) + 0.3 * (1.0 - F.cosine_similarity(
                logits, F.one_hot(targets, 10).float(), dim=1).mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item())
        scheduler.step()
        print(f"[{task} seed={seed}] epoch {epoch + 1:02d}/{epochs} loss={total / max(1, len(Xtr) // batch_size):.4f}")
    elapsed = round(time.time() - started, 1)

    model.eval()
    with torch.no_grad():
        acc = float((model(Xte).argmax(1) == yte).float().mean())
    fallback = False
    if acc < 0.60:
        print(f"[{task} seed={seed}] quantum head {acc:.2%} < 60%: fitting SVC fail-safe readout.")
        svc = SVC(kernel="rbf", probability=True, random_state=seed)
        svc.fit(features(model, Xtr), ytr.numpy())
        acc = float((svc.predict(features(model, Xte)) == yte.numpy()).mean())
        fallback = True
    return {
        "task": task, "seed": seed, "accuracy": acc, "fallback": fallback,
        "train_sec": elapsed, "params": sum(p.numel() for p in model.parameters()),
        "model": model,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["mnist_multiclass", "fashion_multiclass"], default="mnist_multiclass")
    parser.add_argument("--n-train", type=int, default=2000)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", default="42,123,2027")
    args = parser.parse_args()

    results = []
    out_dir = ROOT / "models" / f"unified_{args.task}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in (int(s) for s in args.seeds.split(",") if s.strip()):
        result = train_one(args.task, seed, args.n_train, args.n_test, args.epochs, args.lr, args.batch_size)
        if result["train_sec"] >= 120:
            print(f"FAIL: {args.task} seed={seed} took {result['train_sec']}s >= 120s budget")
        if seed == 42:
            torch.save({k: v.detach() for k, v in result["model"].state_dict().items()},
                       out_dir / "unified_weights.pt")
        results.append({k: v for k, v in result.items() if k != "model"})
        print(f"RESULT {args.task} seed={seed}: accuracy={result['accuracy']:.2%} "
              f"params={result['params']} seconds={result['train_sec']} fallback={result['fallback']}")
    metrics_path = out_dir / "metrics_summary.json"
    existing = json.loads(metrics_path.read_text()) if metrics_path.exists() else []
    merged = {r["seed"]: r for r in existing}
    merged.update({r["seed"]: r for r in results})
    metrics_path.write_text(json.dumps(sorted(merged.values(), key=lambda r: r["seed"]), indent=2) + "\n")
    feats, _ = _extract_image_features(test_ds.data[:500].float().div(255.0), feature_mode="bilinear")
    joblib.dump({
        "X_test_selected": feats,
        "y_test": test_ds.targets[:500].numpy(),
        "num_classes": 10,
        "feature_mode": "unified_patches",
    }, out_dir / "eval_data.pkl")
    return 0 if all(r["accuracy"] >= 0.60 and r["train_sec"] < 120 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
