"""Explicit command grammar for the offline Copilot; unknown prose never executes."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class LocalRequest:
    intent: str | None = None
    target: str | None = None
    reply: str | None = None


_COMMANDS = {
    "summarize_dataset": r"(?:summari[sz]e(?: my| the)? (?:active )?(?:dataset|study)|(?:dataset|study) summary|describe (?:my|the) dataset)",
    "workspace_status": r"(?:(?:show |get )?(?:workspace|model) status|what is the status of my model\??|what is my current workspace status\??)",
    "list_studios": r"(?:list (?:the )?studios|studios|studio overview)",
    "list_domains": r"(?:list (?:(?:the|all) )?(?:industry )?domains|domains|domain|industry plugins)",
    "domain_validate": r"validate(?: the)? domain\s+[\w\"'-]+",
    "profile_quality": r"(?:profile(?: data)? quality(?: and suggest next steps)?|(?:show |run )?(?:data )?quality(?: scorecard)?)",
    "run_eda": r"(?:run (?:automated )?eda|eda|profile|explore(?: my| the)? data|show correlations)",
    "train_automl": r"(?:(?:run|train|start) automl(?: models)?|train (?:a )?model)",
    "pareto_automl": r"(?:run|train) (?:green(?:-ai)? |pareto )automl",
    "clean_data": r"(?:clean(?: my| the)?(?: active)? data(?:set)?|clean missing values and outliers|clean detected data issues|impute missing values|deduplicate data)",
    "run_forecast": r"(?:run (?:a )?forecast(?:ing)?(?: tournament)?|forecast)",
    "run_causal": r"run causal(?: inference)?(?: confounders\s*=\s*\[[\w,\s]*\])?",
    "explain_model": r"(?:explain(?: my| the)? (?:model|predictions)(?: with shap(?:/lime)?)?|run shap)",
    "audit_fairness": r"(?:audit fairness(?: & robustness)?|run fairness audit)",
    "generate_pipeline_code": r"(?:generate|export) (?:production |a )?pipeline(?: code)?",
    "register_model": r"register (?:model|to model registry)",
    "promote_model": r"promote model",
    "root_cause_diagnosis": r"(?:run |re-run )?root[- ]cause diagnos(?:is|tics)",
    "twin_control": r"run (?:twin control|mpc|closed[- ]loop control)",
    "split_lock": r"(?:enforce|run|re-run) split[ _]lock",
    "pii_audit": r"(?:run )?pii audit|pseudonymize data",
}


def parse_local_request(message: str) -> LocalRequest:
    """Recognize a single explicit command, with an optional trailing target.

    This intentionally does not interpret general English, negation or compound
    requests. A parameter's text cannot become another command's routing keyword.
    """
    text = message.strip().rstrip(".!")
    if re.search(r"\b(?:not|never|without|avoid|stop|cancel)\b|\b(?:don't|don’t|do\s+not)\b", text, re.I):
        return LocalRequest(reply="No action was taken. Local mode does not execute negated or conditional instructions. Send one explicit command when you want an action.")
    if re.fullmatch(r"(?:what is|explain) automl\??", text, re.I):
        return LocalRequest(reply="AutoML compares candidate models on development data, selects a model, and evaluates it on a reserved holdout. No training was started. To request training, use Run AutoML target=<column>.")
    if re.match(r"predict\b", text, re.I):
        return LocalRequest(reply="No training was started. Use Studio 06's single or batch prediction controls to score with an existing model.")
    text = re.sub(r"^please\s+", "", text, flags=re.I)
    target_match = re.search(r'''\s+target\s*[=:]\s*(?:"([^"\n]+)"|'([^'\n]+)'|([\w.-]+))$''', text, re.I)
    target = next((group for group in target_match.groups() if group is not None), None) if target_match else None
    command = text[:target_match.start()].strip() if target_match else text
    for intent, pattern in _COMMANDS.items():
        if re.fullmatch(pattern, command, re.I):
            if target is not None and intent not in {
                "train_automl", "pareto_automl", "run_forecast", "explain_model",
                "audit_fairness", "run_eda", "generate_pipeline_code", "split_lock",
            }:
                return LocalRequest(reply="No action was taken. This command does not accept a target parameter.")
            return LocalRequest(intent=intent, target=target)
    return LocalRequest(reply="No action was taken. Local mode accepts one explicit command, such as Summarize my active dataset, Workspace status, Show correlations, or Run AutoML target=<column>. General questions and compound instructions require clarification.")
