"""
=============================================================================
Designed and Engineered by: Yuvanesh KS (Alias: North-Abyss)
GitHub: https://github.com/North-Abyss
License: CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike)

Preprocessing & Ternary Encoding:
  - Lossy Quantization: Standardizes features and discretizes via training-set
    median (binary) or tertiles (3-level ternary {0, 1, 2}).
  - Bijective Register Packing (2^3 -> 3^2): Losslessly packs 3 binary bits
    into 2 ternary trits (1.5x wire reduction with zero additional loss).
=============================================================================
"""
from typing import Optional
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from .loader import DataBundle


class Preprocessor:
    """Preprocesses visual/tabular descriptors into ternary quantum register states."""

    def __init__(self, encoding_mode: str = "radix_pack", n_wires: int = 8):
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.encoding_mode = encoding_mode
        self.n_wires = n_wires
        self.thresholds: Optional[np.ndarray] = None
        self.q33: Optional[np.ndarray] = None
        self.q66: Optional[np.ndarray] = None

    def fit_transform(self, bundle: DataBundle) -> DataBundle:
        X_tr_imp = np.asarray(self.imputer.fit_transform(bundle.X_train), dtype=np.float32)  # type: ignore[arg-type]
        X_te_imp = np.asarray(self.imputer.transform(bundle.X_test), dtype=np.float32)  # type: ignore[arg-type]
        X_train = np.asarray(self.scaler.fit_transform(X_tr_imp), dtype=np.float32)  # type: ignore[arg-type]
        X_test = np.asarray(self.scaler.transform(X_te_imp), dtype=np.float32)  # type: ignore[arg-type]

        if self.encoding_mode == "radix_pack":
            self.thresholds = np.median(X_train, axis=0)
            X_train_bin = (X_train > self.thresholds).astype(int)
            X_test_bin = (X_test > self.thresholds).astype(int)
            X_train_comp = self.batch_compress(X_train_bin)
            X_test_comp = self.batch_compress(X_test_bin)
        elif self.encoding_mode == "native_ternary":
            # Take top n_wires features and quantize directly into {0, 1, 2} trits
            X_tr_sub = X_train[:, : self.n_wires]
            X_te_sub = X_test[:, : self.n_wires]
            self.q33 = np.quantile(X_tr_sub, 0.33, axis=0)
            self.q66 = np.quantile(X_tr_sub, 0.66, axis=0)
            X_train_comp = ((X_tr_sub > self.q33).astype(int) + (X_tr_sub > self.q66).astype(int)).astype(np.float32)
            X_test_comp = ((X_te_sub > self.q33).astype(int) + (X_te_sub > self.q66).astype(int)).astype(np.float32)
        else:
            raise ValueError(f"Unsupported encoding_mode: {self.encoding_mode}")

        return DataBundle(
            X_train=X_train_comp,
            X_test=X_test_comp,
            y_train=bundle.y_train,
            y_test=bundle.y_test,
            feature_names=bundle.feature_names,
            dataset_name=f"{bundle.dataset_name} ({self.encoding_mode})",
            num_classes=bundle.num_classes,
        )

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Applies fitted imputation, scaling, quantization, and packing at inference time."""
        X_imp = np.asarray(self.imputer.transform(X), dtype=np.float32)  # type: ignore[arg-type]
        X_scl = np.asarray(self.scaler.transform(X_imp), dtype=np.float32)  # type: ignore[arg-type]
        if self.encoding_mode == "radix_pack":
            assert self.thresholds is not None, "Preprocessor must be fitted before transform()."
            X_bin = (X_scl > self.thresholds).astype(int)
            return self.batch_compress(X_bin)
        assert self.q33 is not None and self.q66 is not None, "Preprocessor must be fitted before transform()."
        X_sub = X_scl[:, : self.n_wires]
        return ((X_sub > self.q33).astype(int) + (X_sub > self.q66).astype(int)).astype(np.float32)

    def transform_binary(self, X: np.ndarray, max_bits: int = 8) -> np.ndarray:
        """Returns binary-thresholded features (truncated to max_bits) for matched qubit baselines."""
        X_imp = np.asarray(self.imputer.transform(X), dtype=np.float32)  # type: ignore[arg-type]
        X_scl = np.asarray(self.scaler.transform(X_imp), dtype=np.float32)  # type: ignore[arg-type]
        thresh = self.thresholds if self.thresholds is not None else np.median(X_scl, axis=0)
        return (X_scl[:, :max_bits] > thresh[:max_bits]).astype(np.float32)

    @staticmethod
    def compress_3bits_to_2trits(binary_vector: np.ndarray) -> np.ndarray:
        """Bijective 2^3 -> 3^2 packing (3 bits -> 2 trits)."""
        remainder = len(binary_vector) % 3
        if remainder != 0:
            binary_vector = np.pad(binary_vector, (0, 3 - remainder), "constant")
        chunks = binary_vector.reshape(-1, 3)
        decimals = np.dot(chunks, np.array([4, 2, 1]))
        trit1 = decimals // 3
        trit0 = decimals % 3
        return np.stack((trit1, trit0), axis=1).flatten().astype(np.float32)

    @classmethod
    def batch_compress(cls, binary_matrix: np.ndarray) -> np.ndarray:
        return np.array([cls.compress_3bits_to_2trits(row) for row in binary_matrix], dtype=np.float32)
