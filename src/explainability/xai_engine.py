"""Real Quantum Kernel SHAP attribution engine wrapping QutritClassifier end-to-end."""
import os
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch


class XAIEngine:
    """Computes Kernel SHAP attributions directly on the trained quantum (or classical) model."""

    def __init__(self, model, X_train_raw: np.ndarray, feature_names, preprocessor=None, output_dir: str = "outputs", num_classes: int = 2):
        self.model = model
        self.preprocessor = preprocessor
        self.feature_names = feature_names
        self.output_dir = output_dir
        self.num_classes = num_classes
        os.makedirs(output_dir, exist_ok=True)

        def predict_wrapper(x: np.ndarray) -> np.ndarray:
            x_arr = np.asarray(x, dtype=np.float32)
            if x_arr.ndim == 1:
                x_arr = x_arr.reshape(1, -1)

            if hasattr(self.model, "forward"):
                x_in = self.preprocessor.transform(x_arr) if self.preprocessor is not None else x_arr
                # Evaluate in bounded mini-batches to keep memory & CPU fast
                preds_list = []
                with torch.no_grad():
                    for start in range(0, len(x_in), 64):
                        xb = torch.tensor(x_in[start : start + 64], dtype=torch.float32)
                        out = self.model(xb).cpu().numpy()
                        preds_list.append(out)
                probs = np.concatenate(preds_list, axis=0)
                if self.num_classes == 2:
                    return probs.reshape(-1)
                # Return max-confidence predicted probability scalar per sample for fast 1D Kernel SHAP
                return np.max(probs, axis=1)
            if hasattr(self.model, "predict_proba"):
                p = self.model.predict_proba(x_arr)
                return p[:, 1] if self.num_classes == 2 else np.max(p, axis=1)
            return self.model.predict(x_arr)

        self.predict_wrapper = predict_wrapper
        bg_size = min(4, X_train_raw.shape[0])
        background = shap.sample(X_train_raw, bg_size, random_state=42)
        self.explainer = shap.KernelExplainer(self.predict_wrapper, background)

    def explain_dataset(self, X_test_raw: np.ndarray, n_samples: int = 10, nsamples_shap: int = 24) -> np.ndarray:
        """Computes mean |SHAP| values across n_samples test inputs directly on the model."""
        X_explain = X_test_raw[: min(n_samples, len(X_test_raw))]
        shap_values = self.explainer.shap_values(X_explain, nsamples=nsamples_shap, silent=True)

        if isinstance(shap_values, list):
            mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
        elif shap_values.ndim == 3:
            mean_abs = np.abs(shap_values).mean(axis=(0, 2))
        else:
            mean_abs = np.abs(shap_values).mean(axis=0)

        order = np.argsort(mean_abs)
        plt.figure(figsize=(8, 4.5), dpi=300)
        plt.barh([self.feature_names[i] for i in order], mean_abs[order], color="#1f77b4", edgecolor="black")
        plt.xlabel("Mean |SHAP Value| (Quantum Output Impact)")
        plt.title("Quantum Kernel SHAP Feature Importance")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "shap_feature_importance.png"), dpi=300)
        plt.close()

        return mean_abs
