"""tabjepa — Self-supervised Tabular JEPA + SADL with XGBoost-style API."""

from tabjepa.config import DatasetProfile, ResolvedConfig
from tabjepa.estimator import BaseTabJEPA, TabJEPAClassifier, TabJEPARegressor

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BaseTabJEPA",
    "TabJEPAClassifier",
    "TabJEPARegressor",
    "DatasetProfile",
    "ResolvedConfig",
]
