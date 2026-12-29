"""Versioned feature and monitoring contracts for signed lifecycle evidence."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from pydantic_core import PydanticCustomError

from omniforge.mlops.evidence import EvidenceRecord, EvidenceStore

Identifier = Annotated[str, Field(min_length=1)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Finite = Annotated[float, Field(allow_inf_nan=False)]


class ContractModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal[1] = 1


class FeatureContract(ContractModel):
    name: Identifier
    dtype: Identifier
    nullable: bool
    allowed_range: tuple[Finite, Finite] | None = None
    allowed_categories: tuple[str, ...] | None = None
    freshness_sla_seconds: int = Field(gt=0)
    completeness_floor: float = Field(ge=0, le=1, allow_inf_nan=False)
    owner: Identifier
    approver: Identifier
    version: Identifier
    deprecation_status: Literal["active", "deprecated", "retired"] = "active"
    transformation_hash: Digest

    @model_validator(mode="after")
    def valid_constraints(self) -> Self:
        if self.allowed_range and self.allowed_range[0] > self.allowed_range[1]:
            raise PydanticCustomError("unordered_feature_range", "Feature range must be ordered.")
        if self.allowed_categories is not None and not self.allowed_categories:
            raise PydanticCustomError("empty_categories", "Declared categories must contain at least one value.")
        return self


class MetricThreshold(ContractModel):
    metric: Identifier
    direction: Literal["above", "below"]
    warning: Finite
    blocking: Finite

    @model_validator(mode="after")
    def ordered_thresholds(self) -> Self:
        if (self.direction == "above" and self.warning > self.blocking) or (
            self.direction == "below" and self.warning < self.blocking
        ):
            raise PydanticCustomError("unordered_thresholds", "Blocking threshold must be at least as severe as warning threshold.")
        return self


class MonitoringContract(ContractModel):
    tenant_id: Identifier
    model_version: Identifier
    reference_dataset_hash: Digest
    feature_contract_versions: tuple[Identifier, ...]
    thresholds: tuple[MetricThreshold, ...] = Field(min_length=1)
    label_delay_seconds: int = Field(ge=0)
    minimum_sample_size: int = Field(gt=0)
    minimum_window_seconds: int = Field(ge=0)

    @model_validator(mode="after")
    def unique_metrics(self) -> Self:
        names = [threshold.metric for threshold in self.thresholds]
        if len(set(names)) != len(names):
            raise PydanticCustomError("duplicate_metrics", "Metric thresholds must be unique.")
        return self


class MonitoringWindow(ContractModel):
    window_start: AwareDatetime
    window_end: AwareDatetime
    metric: Identifier
    value: Finite | None
    sample_count: int = Field(ge=0)

    @model_validator(mode="after")
    def ordered_window(self) -> Self:
        if self.window_end <= self.window_start:
            raise PydanticCustomError("unordered_window", "Monitoring window end must follow its start.")
        return self


def record_monitoring_window(
    store: EvidenceStore, contract: MonitoringContract, window: MonitoringWindow,
    *, idempotency_key: str,
) -> EvidenceRecord:
    """Evaluate a window and persist its contract, measurement and decision together."""
    from omniforge.core.exceptions import MLOpsError

    if store.tenant_id != contract.tenant_id:
        raise MLOpsError("Monitoring contract belongs to another tenant.")
    threshold = next((item for item in contract.thresholds if item.metric == window.metric), None)
    if threshold is None:
        raise MLOpsError("Monitoring metric is absent from the contract.")
    status = "healthy"
    duration = (window.window_end - window.window_start).total_seconds()
    if window.value is None or window.sample_count < contract.minimum_sample_size or duration < contract.minimum_window_seconds:
        status = "insufficient_evidence"
    else:
        value = window.value if threshold.direction == "above" else -window.value
        warning = threshold.warning if threshold.direction == "above" else -threshold.warning
        blocking = threshold.blocking if threshold.direction == "above" else -threshold.blocking
        if value >= blocking:
            status = "unhealthy"
        elif value >= warning:
            status = "warning"
    import json

    payload = json.dumps({
        "contract": contract.model_dump(mode="json"), "window": window.model_dump(mode="json"),
        "status": status, "automatic_approval_eligible": status == "healthy",
    }, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    record = EvidenceRecord.create(
        artifact=payload, tenant_id=store.tenant_id, evidence_type="monitoring_window", version="1",
        subject_ids=(contract.model_version,), produced_at=window.window_end, signer=store.signer,
    )
    return store.put(record, payload, idempotency_key=idempotency_key)
