"""Feature engineering, selection, dense embeddings, and feature store integration."""

from omniforge.features.embeddings import EmbeddingGenerator
from omniforge.features.engineering import FeatureConfig, FeatureEngineeringPipeline
from omniforge.features.inverse_regression import InverseRegressionProjection, fit_inverse_regression
from omniforge.features.manifold import ManifoldProjection, fit_manifold
from omniforge.features.selection import FeatureSelectionReport, FeatureSelector
from omniforge.features.store_client import FeatureStoreClient

__all__ = [
    "EmbeddingGenerator",
    "FeatureConfig",
    "FeatureEngineeringPipeline",
    "FeatureSelectionReport",
    "FeatureSelector",
    "FeatureStoreClient",
    "InverseRegressionProjection",
    "ManifoldProjection",
    "fit_inverse_regression",
    "fit_manifold",
]
