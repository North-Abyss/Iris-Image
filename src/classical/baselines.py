"""
=============================================================================
Designed and Engineered by: Yuvanesh KS (Alias: North-Abyss)
GitHub: https://github.com/North-Abyss
License: CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike)

Classical baselines with dynamic exact parameter counting.
=============================================================================
"""
import json
import warnings
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
import xgboost as xgb

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def count_model_parameters(model_obj) -> int:
    """Computes exact trainable parameter or tree-node count dynamically from a fitted model."""
    m = getattr(model_obj, "model", model_obj)
    if hasattr(m, "named_steps"):
        # Pipeline (e.g., StandardScaler + LogisticRegression)
        m = list(m.named_steps.values())[-1]

    if isinstance(m, LogisticRegression):
        return m.coef_.size + m.intercept_.size
    if isinstance(m, MLPClassifier):
        return int(sum(c.size for c in m.coefs_) + sum(b.size for b in m.intercepts_))
    if isinstance(m, CalibratedClassifierCV):
        # Count support vector weights + dual coefficients across calibrated folds
        total = 0
        for cal in m.calibrated_classifiers_:
            est = cal.estimator
            total += est.support_vectors_.size + est.dual_coef_.size + est.intercept_.size
        return total
    if isinstance(m, SVC):
        return m.support_vectors_.size + m.dual_coef_.size + m.intercept_.size
    if isinstance(m, RandomForestClassifier):
        return sum(t.tree_.node_count for t in m.estimators_)
    if isinstance(m, xgb.XGBClassifier):
        dumps = m.get_booster().get_dump(dump_format="json")
        def _count_nodes(node):
            return 1 + sum(_count_nodes(ch) for ch in node.get("children", []))
        return int(sum(_count_nodes(json.loads(tree_str)) for tree_str in dumps))
    return 0


class LogisticRegressionBaseline:
    """Minimal-parameter classical linear baseline."""

    def __init__(self, random_state: int = 42, max_iter: int = 1000):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=max_iter, random_state=random_state))
        self.name = "Logistic Regression"

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class SVMBaseline:
    def __init__(self, random_state: int = 42):
        base_svm = SVC(kernel="rbf", random_state=random_state)
        self.model = CalibratedClassifierCV(estimator=base_svm, ensemble=False)
        self.name = "SVM (RBF)"

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class RandomForestBaseline:
    def __init__(self, n_estimators: int = 100, random_state: int = 42):
        self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
        self.name = "Random Forest"

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class XGBoostBaseline:
    def __init__(self, random_state: int = 42):
        self.model = xgb.XGBClassifier(eval_metric="logloss", random_state=random_state)
        self.name = "XGBoost"

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class MLPBaseline:
    """2-Layer Dense MLP (64-32) matching standard benchmark specification."""

    def __init__(self, hidden_layer_sizes=(64, 32), random_state: int = 42, max_iter: int = 2000):
        self.model = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes, max_iter=max_iter, random_state=random_state)
        self.name = "Classical MLP (64-32)"

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def get_all_baselines(random_state: int = 42):
    """Returns all classical baseline models seeded reproducibly."""
    return [
        LogisticRegressionBaseline(random_state=random_state),
        SVMBaseline(random_state=random_state),
        RandomForestBaseline(random_state=random_state),
        XGBoostBaseline(random_state=random_state),
        MLPBaseline(random_state=random_state),
    ]
