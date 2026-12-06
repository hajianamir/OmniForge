"""AutoML: Multi-Backend AutoML Hub (Native Stacking/Genetic/Bayesian + AutoGluon/TPOT/H2O/Auto-sklearn/FLAML), Pipeline Search, HPO & NAS."""

from omniforge.automl.backends import (
    AutoMLBackendHub,
    GeneticPipelineAutoML,
    MetaFeatureWarmStartAutoML,
    MetaLearningBayesianAutoML,
    MultiBackendAutoMLResult,
    MultiLayerStackingAutoML,
    probe_automl_backends,
)
from omniforge.automl.fidelity import (
    Choice,
    Fidelity,
    FidelityBracket,
    FidelityJob,
    FidelityRecord,
    FloatRange,
    MultiFidelityScheduler,
    hyperband_brackets,
)
from omniforge.automl.nas import NeuralArchitectureSearcher
from omniforge.automl.optimizer import HPOResult, HyperparameterOptimizer
from omniforge.automl.pipeline_search import AutoMLPipelineSearch, AutoMLResult

__all__ = [
    "AutoMLBackendHub",
    "AutoMLPipelineSearch",
    "AutoMLResult",
    "Choice",
    "Fidelity",
    "FidelityBracket",
    "FidelityJob",
    "FidelityRecord",
    "FloatRange",
    "GeneticPipelineAutoML",
    "HPOResult",
    "HyperparameterOptimizer",
    "MetaFeatureWarmStartAutoML",
    "MetaLearningBayesianAutoML",  # deprecated alias
    "MultiBackendAutoMLResult",
    "MultiLayerStackingAutoML",
    "MultiFidelityScheduler",
    "NeuralArchitectureSearcher",
    "hyperband_brackets",
    "probe_automl_backends",
]
