"""tabjepa — Self-supervised Tabular & Multimodal Vision-Tabular JEPA with XGBoost-style API."""

from tabjepa.config import DatasetProfile, ResolvedConfig
from tabjepa.estimator import BaseTabJEPA, TabJEPAClassifier, TabJEPARegressor
from tabjepa.multimodal_estimator import (
    BaseTabJEPAMultimodal,
    TabJEPAMultimodalClassifier,
    TabJEPAMultimodalRegressor,
)
from tabjepa.vision import VISION_BACKBONES, VisionBackboneSpec, VisionFeatureExtractor

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "BaseTabJEPA",
    "TabJEPAClassifier",
    "TabJEPARegressor",
    "BaseTabJEPAMultimodal",
    "TabJEPAMultimodalClassifier",
    "TabJEPAMultimodalRegressor",
    "VisionFeatureExtractor",
    "VisionBackboneSpec",
    "VISION_BACKBONES",
    "DatasetProfile",
    "ResolvedConfig",
]
