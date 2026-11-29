# Release verification

Qualify a release profile against a specific Git revision and the SHA-256 of each distributed artifact. Attach the workflow run, runner OS and architecture, interpreter or container versions, dependency lock digest, executed checks, and skipped checks to the release record. Record the owner responsible for sign-off and the supported deployment limits. A branch CI run qualifies only the jobs and configurations it actually exercised.

| Release profile | Evidence to attach |
| --- | --- |
| Linux Python SDK and Workbench | Python 3.12 and 3.13 suites, installed wheel resources and typing, Chromium Workbench flows, and latency fixture results from OmniForge CI |
| Linux containers | The native amd64 and arm64 jobs, image digests, SBOMs, and signed registry verification after container replacement |
| Shared Redis rate limiting | Both Python CI jobs against the pinned Redis service image |
| Windows x64 tiered installer | Windows installer workflow, installer checksum, clean install, shortcut startup, repair, reinstall, uninstall, and the requested pack imports. Record a separate cross-version upgrade from the previous supported installer. |
| Optional dependencies and enterprise connectors | Run each supported connector or backend against its stated version. Record the service and driver, fit or query, inference where applicable, and recovery after restart. |
| Production and regional deployment | Record concurrency and sustained-load limits, backup and tested restore, data flows and retention, locale and time-zone coverage, accessibility results, and the supported browser and region list. Identify the deployment owner for any applicable legal and contractual assessment. |

For scientific workflows, include the dataset revision, study scope and exclusions, cohort or split identifier, model and artifact digest, feature schema, and metric convention and units. Collect those identifiers from intake, evaluation, the signed workspace or registry, and the report before comparing the results. Studio forecast calibration records lead-specific evidence from later windows. The standalone ML forecaster's native intervals are heuristic and state their coverage limitation. Financial tail risk uses signed one-period loss, while diagnostic and simulation tails retain signed source units.

A green serial browser run qualifies the exercised browser flows. Use the parallel live Workbench check for concurrent request regression coverage and a separate deployment load test when defining production capacity.
