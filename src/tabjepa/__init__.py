"""tabjepa — Self-supervised Tabular, 3D Set/Sequence, and Multimodal Vision-Tabular JEPA."""

from tabjepa.config import DatasetProfile, ResolvedConfig
from tabjepa.estimator import BaseTabJEPA, TabJEPAClassifier, TabJEPARegressor
from tabjepa.multimodal_estimator import (
    BaseTabJEPAMultimodal,
    TabJEPAMultimodalClassifier,
    TabJEPAMultimodalRegressor,
)
from tabjepa.set_estimator import (
    BaseTabJEPASet,
    TabJEPASetClassifier,
    TabJEPASetRegressor,
)
from tabjepa.set_jepa import prepare_relational_set
from tabjepa.vision import VISION_BACKBONES, VisionBackboneSpec, VisionFeatureExtractor

__version__ = "0.6.0"

__all__ = [
    "__version__",
    "BaseTabJEPA",
    "TabJEPAClassifier",
    "TabJEPARegressor",
    "BaseTabJEPASet",
    "TabJEPASetClassifier",
    "TabJEPASetRegressor",
    "prepare_relational_set",
    "BaseTabJEPAMultimodal",
    "TabJEPAMultimodalClassifier",
    "TabJEPAMultimodalRegressor",
    "VisionFeatureExtractor",
    "VisionBackboneSpec",
    "VISION_BACKBONES",
    "DatasetProfile",
    "ResolvedConfig",
]
