"""Authenticated monitoring policy configuration for the model registry."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path
from pydantic import BaseModel, ConfigDict, Field

from omniforge.api.auth import require_permission
from omniforge.core.security import ArtifactSigner
from omniforge.core.types import Principal
from omniforge.mlops.evidence import EvidenceStore
from omniforge.mlops.monitoring_gate import MonitoringManifest

router = APIRouter(prefix="/api/v1/registry", tags=["MLOps"])
ModelName = Annotated[str, Path(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")]


class MonitoringBindingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    manifest: MonitoringManifest
    evidence_ids: dict[str, str] = Field(max_length=100)


@router.post("/{model_name}/monitoring/require")
def require_model_monitoring(
    model_name: ModelName, principal: Principal = Depends(require_permission("model:promote")),
) -> dict[str, Any]:
    from omniforge.api.workbench import get_tenant_registry

    registry = get_tenant_registry(principal)
    registry.require_monitoring(model_name, principal=principal)
    return {"model_name": model_name, "monitoring_required": True}


@router.post("/{model_name}/v{version}/monitoring")
def bind_model_monitoring(
    model_name: ModelName, version: Annotated[int, Path(ge=1)], request: MonitoringBindingRequest,
    principal: Principal = Depends(require_permission("model:promote")),
) -> dict[str, Any]:
    from omniforge.api.workbench import get_tenant_registry

    registry = get_tenant_registry(principal)
    store = EvidenceStore(registry.db_path.parent / "lifecycle_evidence.db", tenant_id=principal.tenant_id, signer=ArtifactSigner())
    for evidence_id in request.evidence_ids.values():
        store.get(evidence_id)
    registry.bind_monitoring(
        model_name, version, manifest=request.manifest, evidence_store=store,
        evidence_ids=request.evidence_ids, principal=principal,
    )
    return {"model_name": model_name, "version": version, "monitoring_bound": True}
