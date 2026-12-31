# Copilot command safety and context remediation

## Verified defects and implemented changes

The offline Copilot previously selected actions from words occurring anywhere in a message. That made questions such as `What is AutoML?` and negated instructions such as `Do not clean my data` reach training or cleaning tools. `Predict price` could start training instead of scoring an existing model. Model-status questions could also reach training, while `Show correlations` did not select EDA.

The local path now parses a single explicit command. Unknown, conditional, negated, compound, or unsupported requests return clarification without invoking tools. `What is AutoML?` receives a short explanation without training. Prediction requests direct the user to Studio 06. `What is the status of my model?` selects the read-only status tool; `Show correlations` selects EDA.

Training and forecasting require an explicit existing target or one selected Workbench target. Targets containing spaces can be quoted: `Run AutoML target="sale price"`. Parameter text is parsed separately from the command, so a target named `clean` cannot trigger cleaning. Explanation and fairness requests no longer train a new model implicitly. Missing carbon measurements are displayed as unavailable instead of raising a formatting exception.

All execution still passes through the existing request-scoped tool allow-list. Recognizing a command is not an authorization grant. Existing principal, tenant, study-lock and Split Lock checks remain in place.

Studio 13 binds its agent memory to the active analysis dataframe's full-content fingerprint, dataset name and target selection. A changed binding discards the old agent's datasets, models and held-out context; removing the dataframe also clears that operational context. An unchanged binding preserves the agent. Existing principal-scope invalidation remains separate. The Workbench model name and target are exposed as read-only status, without copying an unverified model or holdout into Copilot memory.

## Studio 13 interface

The studio explicitly identifies local command mode and says that no external language model is connected there. Each successful response exposes its provider and tool execution details, including arguments and results returned by the API. A native disclosure provides keyboard access to those details. Suggestions populate an editable command draft; only submitting the form executes it. Beginning another request clears the previous execution details, and an interrupted request does not present old tools as evidence for the new request.

The command input has a visible associated label. Native form submission handles Enter without a custom keyboard handler. JSON tool results are rendered as text, not HTML.

## Supported command examples

| Purpose | Example |
| --- | --- |
| Dataset summary | `Summarize my active dataset` |
| Copilot and Workbench model status | `Workspace status` |
| Quality report | `Profile data quality` |
| Exploratory analysis | `Show correlations` |
| Explicit cleaning | `Clean my data` |
| Explicit model search | `Run AutoML target=price` |
| Forecasting | `Run forecast target=sales` |
| Existing Copilot model explanation | `Explain model target=price` |
| Existing Copilot model fairness audit | `Audit fairness target=outcome` |
| Studio catalogue | `List studios` |

The complete accepted grammar is in `src/omniforge/copilot/local_requests.py`. This deliberately replaces permissive keyword matching; arbitrary natural-language paraphrases are not guaranteed to execute.

## Remaining work, in priority order

1. Bind Workbench models, preprocessing, dataset identity and verified holdout evidence as one contract before allowing Studio 13 to score, explain or audit a Studio 06 model. Showing the model name is not that binding. Continue using the dedicated studios for those operations.
2. Make Copilot-produced datasets, models and reports participate in the Workbench mutation/invalidation lifecycle, with explicit publication semantics. Copilot tools still maintain their own memory; a successful cleaning/training tool result does not certify that the corresponding Workbench studio artifact was replaced. Audit Split Lock changes independently of dataframe and target changes.
3. Add explicit, validated parameters for commands that currently rely on tool defaults, particularly registry promotion identity/version, forecasting horizon and causal treatment/outcome definitions. Replace remaining prose suggestions with supported commands or links to the appropriate studio.
4. Provide an explicit, authorized Studio 13 provider configuration workflow if external LLM use is desired, with availability checks and end-to-end provider tests. SDK/REST provider support is separate; this change does not activate it or certify provider quality.
5. Expand task-success evaluation beyond dispatch tests: complete multi-turn workflows, recovery after failures, evidence accuracy and output usefulness across datasets and permission roles.

## Verification scope

Regression tests cover dispatch refusals, explicit target routing, authorization enforcement, same-name dataframe replacement, target changes, dataset removal, read-only Workbench model status and the real HTTP chat route. Browser tests cover native keyboard submission, provider/tool disclosure, suggestion drafting and stale execution-detail removal after an error. Existing Copilot, governance, API and studio permission regressions are also run.

These are Linux checks. They do not constitute Windows installer validation, external-provider certification or a new full-suite performance benchmark. Prior suite-wide benchmark records retain their original revision and scope.

### Results for this change

Baseline: `94a8066`. Checks below were run against the accompanying implementation and rebuilt SPA.

- Python regression selection: **191 passed**, one upstream Starlette/httpx deprecation warning, **52.77 seconds**. Selection: `test_copilot_local_requests`, `test_copilot_workbench_context`, `test_copilot_ops`, `test_copilot_governance_seam`, `test_copilot_domain_validation`, `test_p0_completion`, `test_remediation_audit_loop`, `test_studio08_permissions`, `test_pass3_api_tenancy_and_studios`, and `test_full_platform`.
- Browser suite: **51 passed, 28 skipped**, **52.2 seconds**, using system Chromium. Skipped cases require the live-backend test configuration; mocked browser checks are not evidence that those live workflows passed in this run.
- `ruff check src tests`: passed.
- `mypy src/omniforge`: passed, 274 source files.
- `npm run build`: TypeScript and Vite passed; generated SPA assets included in the change.
- `git diff --check`: passed.

The expanded regression selection initially found three unsupported read-only legacy phrases. Exact aliases for `What is my current workspace status?`, `Profile data quality and suggest next steps`, and `List all industry domains` were restored before the final 191-test run. The negation and compound-action refusal regressions still passed.
