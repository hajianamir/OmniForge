# December audit P0 access and runtime changes

These changes apply to the Workbench API and the Python SDK. Use the individual route dependencies as the authority for service accounts that use explicit scopes. Role grants and explicit scopes are additive.

## Workbench execution permissions

| Permission | Routes | Built-in roles |
|---|---|---|
| `analysis:execute` | Studio 01 profile, quality and advanced audit, Studio 02 clustering, anomaly and mining operations, Studio 04 EDA and hypothesis, Studio 07 explanation, Studio 09 NLP, vision, graph, recommendation and survival, chart generation | Analyst, MLOps Engineer, Data Scientist, Admin, Platform Admin |
| `forecast:execute` | Studio 08 forecast | Analyst, MLOps Engineer, Data Scientist, Admin, Platform Admin |
| `causal:execute` | Studio 08 causal | Analyst, Data Scientist, Admin, Platform Admin |
| `optimization:execute` | Studio 08 optimize | Analyst, Data Scientist, Admin, Platform Admin |
| `simulation:execute` | Studio 08 simulate | Analyst, Data Scientist, Admin, Platform Admin |

A Viewer has none of these execution grants by default. Studio 06 AutoML still requires `model:train`. Clients that use explicit scopes for Studio 08 must grant the relevant execution permission. The REST modeling API and Copilot tools retain their own permission checks.

Read-only operations include workbook sheet enumeration. Theme changes affect presentation only. Both require `data:read`. Job listing, inspection and cancellation require `pipeline:read` and retain the existing owner checks. Separate read-only statistical endpoints such as fixed-horizon mean comparison retain their existing reader contracts.

## Copilot

Both chat endpoints require `copilot:use`. The REST chat session key includes tenant, subject, roles and scopes. Studio 13 is local and serializes chat turns using the study lock. A change in authorization scope clears the active Studio 13 conversation. The REST API checks `data:write` for uploaded records.

Explicit remote provider selection fails if credentials are missing or the request fails. Select `local` explicitly to use the deterministic planner. Remote Azure and Ollama endpoints require HTTPS with a vetted destination. Local Ollama accepts loopback HTTP. Provider calls ignore proxy settings inherited from the environment.

## Model storage and serving

For multi-tenant SDK applications, derive the tenant from the authenticated principal and use `ModelRegistry.for_tenant(principal.tenant_id, workspace)`. Create a separate `ModelServingEngine(registry)` for each tenant. The caller must keep the resulting handles private to that tenant. The unscoped constructor remains available for single-store applications. The HTTP default tenant retains its historical store.

A batch pins one model deployment and variant before scoring the first chunk. Telemetry counts completed chunks. A fairness override requires at least two words. This is a syntax check only. Reviewers remain responsible for evaluating the justification and evidence.

## Logging

Authenticated requests bind the tenant identifier for request logging. JSON redaction preserves fractional values and masks Luhn-valid card numbers and supported secret patterns. Pattern matching cannot guarantee removal of arbitrary secrets. Keep credentials and raw records out of log fields.
