"""Studio 13 (Context-Aware AI Analytics Copilot) router."""

from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, Header

from omniforge.api.auth import require_permission
from omniforge.api.copilot_scope import chat_for_principal
from omniforge.api.studios.schemas import CopilotReq
from omniforge.copilot import OmniForgeCopilotAgent
from omniforge.core.types import Principal
from omniforge.core.utils import to_json_object

router = APIRouter(tags=["workbench-s13"])


def _wb() -> Any:
    from omniforge.api import workbench as wb

    return wb


@router.post("/s13/chat", dependencies=[Depends(require_permission("copilot:use"))])
def s13_chat(req: CopilotReq, x_session_id: str | None = Header(default="default"),
             principal: Principal = Depends(require_permission("copilot:use"))) -> dict[str, Any]:
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    with _wb().study_lock(state):
        scope = (principal.tenant_id, principal.subject, sorted(principal.roles), sorted(principal.scopes))
        if state.get("uap_copilot_scope") != scope:
            state.pop("uap_copilot", None)
            state.pop("uap_chat_history", None)
            state["uap_copilot_scope"] = scope
        from omniforge.core.performance import compute_df_fingerprint

        raw_df = state.get("uap_df")
        analysis_df = _wb().get_analysis_dataframe(state, raw_df) if isinstance(raw_df, pd.DataFrame) and not raw_df.empty else None
        name = str(state.get("uap_dataset_name") or "active_dataset")
        targets = tuple(state.get("uap_targets") or ())
        binding = (name, compute_df_fingerprint(analysis_df), targets) if analysis_df is not None else None
        if state.get("uap_copilot_data_binding") != binding:
            # Old models/holdouts and derived datasets must not cross a changed
            # study scope, even when the uploaded file retains the same name.
            state.pop("uap_copilot", None)
        state["uap_copilot_data_binding"] = binding
        copilot = state.get("uap_copilot")
        if copilot is None:
            copilot = OmniForgeCopilotAgent(provider="local")
            state["uap_copilot"] = copilot
        copilot.memory.working_state["active_target"] = targets[0] if len(targets) == 1 and analysis_df is not None and targets[0] in analysis_df else None
        copilot.memory.working_state["workbench_context"] = {
            "active_model_name": state.get("uap_active_model_name") if state.get("uap_active_model") is not None else None,
            "active_model_target": state.get("uap_active_model_target") if state.get("uap_active_model") is not None else None,
            "selected_targets": list(targets),
        }
        if analysis_df is not None:
            copilot.load_dataframe(analysis_df, name=name)
            bindings = copilot.memory.working_state.setdefault("split_locks", {})
            lock = state.get("uap_split_lock")
            if lock and lock.get("active"):
                bindings[name] = {
                    "lock": lock, "fingerprint": compute_df_fingerprint(analysis_df), "workbench": True,
                }
            elif bindings.get(name, {}).get("workbench"):
                bindings.pop(name)
        reply = chat_for_principal(copilot, req.message, principal)
        dump: dict[str, Any] = reply.model_dump() if hasattr(reply, "model_dump") else {"reply": str(reply)}
        ans = str(dump.get("reply") or dump.get("answer") or dump.get("content") or str(reply))
        suggested_actions = list(dump.get("suggested_next_steps") or dump.get("suggested_actions") or [])
        tool_calls = list(dump.get("tools_executed") or dump.get("tool_calls") or [])
        provider_used = str(dump.get("provider_used") or getattr(copilot, "provider", "local"))
        history = state.setdefault("uap_chat_history", [])
        history.append({"role": "user", "text": req.message})
        history.append({"role": "assistant", "text": ans})
        payload = to_json_object(
            {
                "reply": ans,
                "provider_used": provider_used,
                "execution_mode": "local_commands",
                "allowed_tools": list(dump.get("allowed_tools") or []),
                "suggested_actions": suggested_actions,
                "tool_calls": tool_calls,
                "history": history[-60:],
            }
        )
        _wb().save_studio_result(state, "s13_chat", payload)
        return payload
