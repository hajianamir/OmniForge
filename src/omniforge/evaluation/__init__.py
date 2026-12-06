"""Evaluation & Responsible AI package: metrics, CV, interpretability, fairness, robustness, conformal, backtesting, cards."""

from omniforge.evaluation.backtesting import BacktestingEngine
from omniforge.evaluation.bayesian_experiment import BayesianABResult, BetaPosterior, bayesian_ab_test
from omniforge.evaluation.bootstrap import BootstrapInterval, bca_interval, cluster_bootstrap_interval
from omniforge.evaluation.cluster_inference import (
    ClusterOLSResult,
    WildClusterResult,
    cluster_robust_ols,
    wild_cluster_bootstrap_test,
)
from omniforge.evaluation.equations import ModelEquationExtractor, ModelEquationReport
from omniforge.evaluation.fairness import FairnessAuditor, FairnessReport
from omniforge.evaluation.holdout_inference import (
    DeLongResult,
    PairedPermutationResult,
    delong_auc_test,
    paired_permutation_test,
)
from omniforge.evaluation.interpretability import InterpretabilityEngine
from omniforge.evaluation.mean_inference import (
    EquivalenceResult,
    MeanContrast,
    NonInferiorityResult,
    cliffs_delta,
    hedges_g,
    non_inferiority_test,
    tost_equivalence,
)
from omniforge.evaluation.metrics import MetricsEvaluator, ProbabilityCalibrator
from omniforge.evaluation.model_cards import DataCard, ModelCard, ModelCardGenerator
from omniforge.evaluation.robustness import ConformalPredictor, RobustnessTester
from omniforge.evaluation.sequential import (
    BernoulliConfidenceSequence,
    BernoulliSPRTResult,
    bernoulli_confidence_sequence,
    bernoulli_sprt,
)
from omniforge.evaluation.validation import CombinatorialPurgedKFold, CrossValidator, PurgedTimeSeriesSplit

__all__ = [
    "BacktestingEngine",
    "BayesianABResult",
    "BernoulliConfidenceSequence",
    "BernoulliSPRTResult",
    "BetaPosterior",
    "BootstrapInterval",
    "ClusterOLSResult",
    "CombinatorialPurgedKFold",
    "ConformalPredictor",
    "CrossValidator",
    "DataCard",
    "DeLongResult",
    "EquivalenceResult",
    "FairnessAuditor",
    "FairnessReport",
    "InterpretabilityEngine",
    "MeanContrast",
    "MetricsEvaluator",
    "ModelCard",
    "ModelCardGenerator",
    "ModelEquationExtractor",
    "ModelEquationReport",
    "NonInferiorityResult",
    "PairedPermutationResult",
    "ProbabilityCalibrator",
    "PurgedTimeSeriesSplit",
    "RobustnessTester",
    "WildClusterResult",
    "bayesian_ab_test",
    "bca_interval",
    "bernoulli_confidence_sequence",
    "bernoulli_sprt",
    "cliffs_delta",
    "cluster_bootstrap_interval",
    "cluster_robust_ols",
    "delong_auc_test",
    "hedges_g",
    "non_inferiority_test",
    "paired_permutation_test",
    "tost_equivalence",
    "wild_cluster_bootstrap_test",
]
