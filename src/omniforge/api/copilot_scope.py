"""Principal-derived permissions for HTTP Copilot turns."""

from __future__ import annotations

from omniforge.api.auth import access_controller
from omniforge.copilot.agent import DEFAULT_CHAT_ALLOWED_TOOLS, CopilotResponse, OmniForgeCopilotAgent
from omniforge.core.exceptions import AuthorizationError, CopilotError
from omniforge.core.types import Principal

_TOOL_PERMISSIONS = {
    **dict.fromkeys(DEFAULT_CHAT_ALLOWED_TOOLS, ("data:read",)),
    "ingest_data": ("data:write",),
    "generate_demo_data": ("data:write",),
    "clean_data": ("data:write",),
    "split_lock": ("data:write",),
    "pii_audit": ("data:write",),
    "train_automl": ("model:train",),
    "pareto_automl": ("model:train",),
    "run_forecast": ("model:train",),
    "run_causal": ("model:train",),
    "root_cause_diagnosis": ("data:read",),
    "twin_control": ("model:train",),
    "generate_pipeline_code": ("pipeline:write",),
    "register_model": ("mlops:write",),
    "promote_model": ("model:deploy",),
}


def chat_for_principal(agent: OmniForgeCopilotAgent, message: str, principal: Principal) -> CopilotResponse:
    """Derive grants anew for every request, including reused agent sessions."""
    permissions = access_controller.get_permissions(principal)
    allowed = sorted(name for name, required in _TOOL_PERMISSIONS.items() if set(required) <= permissions)
    try:
        return agent.chat(message, allowed_tools=allowed)
    except CopilotError as exc:
        if "tool" in exc.context and "allowed" in exc.context:
            raise AuthorizationError("The requested Copilot tool is outside this principal's permissions.") from exc
        raise
