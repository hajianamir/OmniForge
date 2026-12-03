"""Finance, Banking & Quant Domain Plugin: Credit Risk, Fraud, VaR, Sharpe, Portfolio Analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from omniforge.core.exceptions import DataValidationError
from omniforge.core.tail_risk import empirical_tail_risk
from omniforge.data.validation import ValidationRule
from omniforge.domains.plugin_sdk import BaseDomainPlugin, DomainMetadata, SampleKPIInputs


class FinanceDomainPlugin(BaseDomainPlugin):
    """Enterprise Finance & Quantitative Analytics plugin (SOX / Basel III / PCI-DSS)."""

    metadata = DomainMetadata(
        name="finance",
        display_name="Finance & Quantitative Analytics",
        description="Credit scoring, AML/fraud detection, algorithmic risk, Value-at-Risk, and portfolio optimization.",
        compliance_frameworks=["SOX", "Basel-III", "PCI-DSS", "GDPR"],
        kpis=["sharpe_ratio", "value_at_risk_95", "expected_shortfall_95", "default_rate", "expected_loss_ratio", "expected_loss_total"],
        kpi_definitions={
            "expected_loss_total": "Sum of default probability × 0.45 loss given default × loan_amount, in common exposure currency units. Requires one finite probability per loan.",
            "expected_loss_ratio": "Expected loss total divided by positive total loan_amount, using the unrounded loss.",
            "sharpe_ratio": "Mean finite daily return divided by sample standard deviation, multiplied by √252. Assumes zero risk-free return. Requires at least three observed returns with nonzero volatility.",
        },
        sample_kpi_inputs={
            "expected_loss_ratio": SampleKPIInputs(columns=["loan_amount"], predictions="default_probability_predictions"),
            "expected_loss_total": SampleKPIInputs(columns=["loan_amount"], predictions="default_probability_predictions"),
        },
        recommended_models=["gradient_boosting", "random_forest", "logistic_regression", "markowitz_optimizer"],
        default_target="default_flag",
        config_file="configs/domains/finance.yaml",
    )

    def engineer_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if {"debt", "income"}.issubset(out.columns):
            out["debt_to_income_ratio"] = out["debt"] / out["income"].where(out["income"].gt(0))
        if {"loan_amount", "collateral_value"}.issubset(out.columns):
            out["loan_to_value_ratio"] = out["loan_amount"] / out["collateral_value"].where(out["collateral_value"].gt(0))
        if {"credit_used", "credit_limit"}.issubset(out.columns):
            out["credit_utilization"] = out["credit_used"] / out["credit_limit"].where(out["credit_limit"].gt(0))
        return out

    def compute_domain_kpis(self, df: pd.DataFrame, *, predictions: np.ndarray | None = None) -> dict[str, float]:
        """Annualized daily Sharpe uses zero risk-free return and 252 periods per year.

        For loan rows, expected loss is in loan-amount units, using a fixed
        LGD of 45%. The loss ratio divides this total by total exposure.
        Undefined ratios are omitted. Unlabelled PDs follow input row order.
        """
        kpis: dict[str, float] = {}
        if "daily_return" in df.columns:
            rets = df["daily_return"].dropna().to_numpy(dtype=float)
            rets = rets[np.isfinite(rets)]
            if len(rets) > 2:
                if rets.min() != rets.max():
                    scaled = rets / np.max(np.abs(rets))
                    kpis["sharpe_ratio"] = round(float(scaled.mean() / scaled.std(ddof=1) * np.sqrt(252)), 4)
                _, _, var95, shortfall95 = empirical_tail_risk(-rets)
                kpis["value_at_risk_95"] = round(var95, 6)
                kpis["expected_shortfall_95"] = round(shortfall95, 6)
        if "default_flag" in df.columns:
            kpis["default_rate"] = round(float(df["default_flag"].mean()), 4)
        if "loan_amount" in df.columns and predictions is not None:
            if isinstance(predictions, (pd.Series, pd.DataFrame)):
                if not df.index.is_unique or not predictions.index.is_unique or len(predictions) != len(df) or not df.index.isin(predictions.index).all():
                    raise DataValidationError("Labeled default probabilities must identify every loan row exactly once.")
                predictions = predictions.reindex(df.index)
            try:
                pd_prob = np.asarray(predictions, dtype=float)
                ead = df["loan_amount"].to_numpy(dtype=float)
            except (TypeError, ValueError) as exc:
                raise DataValidationError("Loan amounts and default probabilities must be numeric.") from exc
            if pd_prob.shape == (len(df), 1):
                pd_prob = pd_prob[:, 0]
            if pd_prob.shape != (len(df),) or not np.isfinite(pd_prob).all() or not ((0 <= pd_prob) & (pd_prob <= 1)).all():
                raise DataValidationError("Supply one finite default probability in [0, 1] per loan row.")
            if not np.isfinite(ead).all() or (ead < 0).any():
                raise DataValidationError("Each loan exposure must be finite and nonnegative.")
            loss = float(np.dot(pd_prob * 0.45, ead))
            exposure = float(ead.sum())
            kpis["expected_loss_total"] = round(loss, 2)
            if exposure > 0:
                kpis["expected_loss_ratio"] = loss / exposure
        return kpis

    def get_validation_rules(self) -> list[ValidationRule]:
        return [
            ValidationRule(name="income_positive", rule_type="range", column="income", params={"min": 0}),
            ValidationRule(name="credit_score_bounds", rule_type="range", column="credit_score", params={"min": 300, "max": 850}),
        ]

    def generate_sample_dataset(self, n_samples: int = 200, random_state: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(random_state)
        income = rng.lognormal(mean=11.0, sigma=0.45, size=n_samples)
        debt = income * rng.uniform(0.05, 0.75, size=n_samples)
        credit_score = np.clip(rng.normal(690, 75, size=n_samples), 320, 850)
        loan_amount = rng.uniform(5_000, 120_000, size=n_samples)
        collateral = loan_amount * rng.uniform(0.8, 1.8, size=n_samples)
        daily_return = rng.normal(0.0005, 0.015, size=n_samples)
        logit = -3.0 + 3.2 * (debt / np.maximum(income, 1.0)) - 0.006 * (credit_score - 650)
        default_flag = (rng.uniform(size=n_samples) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
        return pd.DataFrame(
            {
                "income": np.round(income, 2),
                "debt": np.round(debt, 2),
                "credit_score": np.round(credit_score, 0),
                "loan_amount": np.round(loan_amount, 2),
                "collateral_value": np.round(collateral, 2),
                "daily_return": np.round(daily_return, 5),
                "default_flag": default_flag,
            }
        )


plugin = FinanceDomainPlugin()
