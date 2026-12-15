"""Dataset loaders for Iris-Image (MNIST binary, MNIST 10-class, Fashion-MNIST 10-class, CSV)."""
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import pandas as pd
from scipy.fft import dctn  # type: ignore[import-untyped]
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import torch
import torch.nn.functional as F


@dataclass
class DataBundle:
    """Standardized container for loaded datasets."""
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    dataset_name: str
    num_classes: int = 2


def _extract_image_features(
    images: torch.Tensor,
    feature_mode: str = "dct_12",
    grid_size: Tuple[int, int] = (4, 3),
) -> Tuple[np.ndarray, List[str]]:
    """
    Zero-parameter feature extraction from (N, 28, 28) uint8/float images to (N, D).
    Modes:
      - 'dct_12': Top 4x3 low-frequency 2D-DCT coefficients (0 learned parameters).
      - 'center_crop': Center 20x20 crop followed by bilinear pooling to grid_size.
      - 'bilinear': Direct bilinear pooling of 28x28 to grid_size.
    """
    imgs = images.float() / 255.0
    n = imgs.shape[0]
    h, w = grid_size

    if feature_mode == "dct_12":
        coeffs = dctn(imgs.numpy(), axes=(1, 2), norm="ortho")[:, :h, :w]
        X = coeffs.reshape(n, h * w).astype(np.float32)
        names = [f"dct_{r}_{c}" for r in range(h) for c in range(w)]
        return X, names

    if feature_mode == "center_crop":
        cropped = imgs[:, 4:24, 4:24].unsqueeze(1)
        pooled = F.interpolate(cropped, size=grid_size, mode="bilinear", align_corners=False)
        X = pooled.view(n, h * w).numpy().astype(np.float32)
        names = [f"pixel_{i}" for i in range(h * w)]
        return X, names

    if feature_mode == "bilinear":
        pooled = F.interpolate(imgs.unsqueeze(1), size=grid_size, mode="bilinear", align_corners=False)
        X = pooled.view(n, h * w).numpy().astype(np.float32)
        names = [f"pixel_{i}" for i in range(h * w)]
        return X, names

    raise ValueError(f"Unsupported feature_mode: {feature_mode}")


def _stratified_subsample(X: np.ndarray, y: np.ndarray, n_samples: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified subsample of exactly n_samples (or full dataset if smaller)."""
    if n_samples >= len(y):
        return X, y
    rng = np.random.RandomState(seed)
    classes = np.unique(y)
    per_class = max(1, n_samples // len(classes))
    indices = []
    for cls in classes:
        cls_idx = np.where(y == cls)[0]
        take = min(per_class, len(cls_idx))
        indices.append(rng.choice(cls_idx, size=take, replace=False))
    chosen = np.concatenate(indices)
    rng.shuffle(chosen)
    return X[chosen], y[chosen]


def load_torchvision_multiclass(
    dataset_kind: str = "mnist",
    n_train: int = 500,
    n_test: int = 500,
    seed: int = 42,
    feature_mode: str = "dct_12",
    grid_size: Tuple[int, int] = (4, 3),
) -> DataBundle:
    """
    Loads 10-class MNIST or Fashion-MNIST using official train/test splits,
    stratified subsampling, and zero-parameter spatial/DCT feature extraction.
    """
    from torchvision import datasets

    if dataset_kind == "mnist":
        datasets.MNIST.mirrors = ["https://ossci-datasets.s3.amazonaws.com/mnist/"]
        ds_train = datasets.MNIST(root="./data", train=True, download=True)
        ds_test = datasets.MNIST(root="./data", train=False, download=True)
        pretty = "MNIST 10-Class"
    elif dataset_kind == "fashion_mnist":
        ds_train = datasets.FashionMNIST(root="./data", train=True, download=True)
        ds_test = datasets.FashionMNIST(root="./data", train=False, download=True)
        pretty = "Fashion-MNIST 10-Class"
    else:
        raise ValueError(f"Unsupported dataset_kind: {dataset_kind}")

    X_tr_all, names = _extract_image_features(ds_train.data, feature_mode=feature_mode, grid_size=grid_size)
    y_tr_all = ds_train.targets.numpy().astype(int)
    X_te_all, _ = _extract_image_features(ds_test.data, feature_mode=feature_mode, grid_size=grid_size)
    y_te_all = ds_test.targets.numpy().astype(int)

    X_train, y_train = _stratified_subsample(X_tr_all, y_tr_all, n_train, seed=seed)
    X_test, y_test = _stratified_subsample(X_te_all, y_te_all, n_test, seed=seed + 1000)

    return DataBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=names,
        dataset_name=f"{pretty} ({feature_mode})",
        num_classes=10,
    )


def load_mnist_binary_dataset(
    classes: Tuple[int, int] = (0, 1),
    n_samples: int = 400,
    img_size: Tuple[int, int] = (4, 3),
    seed: int = 42,
    feature_mode: str = "bilinear",
) -> DataBundle:
    """Loads binary MNIST subset for sanity-check / historical comparison."""
    from torchvision import datasets

    datasets.MNIST.mirrors = ["https://ossci-datasets.s3.amazonaws.com/mnist/"]
    ds_train = datasets.MNIST(root="./data", train=True, download=True)

    mask = (ds_train.targets == classes[0]) | (ds_train.targets == classes[1])
    imgs = ds_train.data[mask][:n_samples]
    targets = (ds_train.targets[mask][:n_samples] == classes[1]).numpy().astype(int)

    X, names = _extract_image_features(imgs, feature_mode=feature_mode, grid_size=img_size)
    X_train, X_test, y_train, y_test = train_test_split(
        X, targets, test_size=0.2, random_state=seed, stratify=targets
    )
    return DataBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=names,
        dataset_name=f"MNIST Binary ({classes[0]} vs {classes[1]})",
        num_classes=2,
    )


def load_wisconsin_breast_cancer(test_size: float = 0.2, random_state: int = 42) -> DataBundle:
    """Loads the Wisconsin Breast Cancer dataset from sklearn."""
    data = load_breast_cancer()
    X, y = data.data, data.target  # type: ignore
    feature_names = list(data.feature_names)  # type: ignore
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return DataBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_names,
        dataset_name="Wisconsin Breast Cancer",
        num_classes=2,
    )


def load_csv_dataset(file_path: str, dataset_name: str = "Custom Dataset", test_size: float = 0.2, random_state: int = 42) -> DataBundle:
    """Loads a dataset from a CSV file."""
    df = pd.read_csv(file_path)
    if "class" in df.columns:
        target_col = "class"
    elif "target" in df.columns:
        target_col = "target"
    else:
        target_col = df.columns[-1]

    y = np.asarray(df[target_col].to_numpy())
    X = np.asarray(df.drop(columns=[target_col]).to_numpy(), dtype=np.float32)
    feature_names = list(df.drop(columns=[target_col]).columns)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return DataBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_names,
        dataset_name=dataset_name,
        num_classes=len(np.unique(y)),
    )
