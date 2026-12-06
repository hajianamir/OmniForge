"""Causal inference and uplift modeling package for OmniForge."""

from omniforge.causal.discovery import CausalGraphResult, discover_causal_graph
from omniforge.causal.honest_forest import (
    ForestEffectInterval,
    HonestCausalForest,
    HonestTreeSplit,
    fit_honest_causal_forest,
)
from omniforge.causal.inference import CausalEffectResult, CausalInferenceEngine
from omniforge.causal.mediation import EValueResult, LinearMediationResult, MediationEffect, e_value, linear_mediation
from omniforge.causal.orthogonal_learners import (
    FittedOrthogonalLearner,
    OrthogonalNuisanceEvidence,
    fit_orthogonal_learner,
)
from omniforge.causal.synthetic_panel import (
    SyntheticPanelPlacebos,
    SyntheticPanelResult,
    synthetic_control,
    synthetic_did,
    synthetic_panel_placebos,
)

__all__ = [
    "CausalEffectResult",
    "CausalInferenceEngine",
    "CausalGraphResult",
    "EValueResult",
    "FittedOrthogonalLearner",
    "ForestEffectInterval",
    "HonestCausalForest",
    "HonestTreeSplit",
    "LinearMediationResult",
    "MediationEffect",
    "OrthogonalNuisanceEvidence",
    "SyntheticPanelPlacebos",
    "SyntheticPanelResult",
    "discover_causal_graph",
    "e_value",
    "fit_honest_causal_forest",
    "fit_orthogonal_learner",
    "linear_mediation",
    "synthetic_control",
    "synthetic_did",
    "synthetic_panel_placebos",
]
