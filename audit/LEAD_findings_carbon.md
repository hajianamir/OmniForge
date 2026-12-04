# Lead Audit Findings — Carbon/Green-AI Accounting (core/carbon.py + core/constants.py)

Auditor: lead. Both files read. Verified against the GHG Protocol / IPCC grid-intensity methodology and the codecarbon/Green-AI energy model.

## Energy model (lines 106-132)
- avg_cpu_util = min(100, (cpu_time_delta/(duration*logical_cores))*100). **OK** — correct normalization of cumulative CPU time across logical cores to a utilization fraction (cpu_time is summed over cores, so dividing by logical_cores converts to per-core average utilization). The min(100,...) cap is correct.
- ram_power = max(0.2, rss_gb * 0.3725). **OK/CHOICE** — the ~0.3725 W/GB DRAM figure is a documented industry rule of thumb (matches the commonly-cited Green-Algorithms / codecarbon DRAM intensity of ~0.37-0.375 W/GB). Disclosed in metadata "modeled_ram_watts_per_gib".
- cpu_power = cpu_tdp * (0.15 + 0.85*(util/100)). **OK** — linear scaling from a 15% idle floor to 100% TDP at full load; a standard power model (idle floor prevents zero-power at zero load). CHOICE but reasonable and disclosed via modeled_cpu_tdp_watts.
- total_power = (cpu + ram + gpu) * pue. **OK** — PUE (power usage effectiveness) multiplies IT power to get facility power; pue>=1 enforced (max(1.0, pue)). Correct GHG Protocol / datacenter convention. Default pue=1.25 is a reasonable disclosed assumption.
- energy_kwh = total_power_w * (duration_s/3600) / 1000. **OK** — W * h = Wh; /1000 -> kWh. Correct.
- emissions_g = energy_kwh * grid_intensity_g_per_kwh. **OK** — the GHG Protocol Scope-2 location-based method (activity × grid emission factor). Correct.
- emissions_kg = g/1000. **OK**.
- GPU power ONLY counted when a gpu_power_reader supplies an actual average reading (not from TDP/device presence alone). **OK** — avoids over-attributing GPU emissions when no GPU was actually used; honest attribution ("gpu_attribution": "workload_telemetry" vs "unavailable").

## codecarbon integration (74-88, 136-149)
- Uses OfflineEmissionsTracker when installed+enabled; falls back to the internal estimator if codecarbon start/stop fails (logged, not fatal). **OK** — lazy optional import with fallback per AGENTS.md rule 2.
- When codecarbon succeeds, its energy and emissions OVERRIDE the modeled estimate. **OK** — defers to the dedicated tool when available.

## Green score (152)
- green_score = 100 * exp(-emissions_g/50). **OK/CHOICE** — a monotone exponentially-decaying relative score (higher = greener); it is a presentation metric, not a physical quantity. Clearly a design CHOICE, not a standards-based quantity, but it is monotone and bounded [0,100].

## Grid intensity constants (constants.py 73-93)
- Per-country gCO2eq/kWh factors (DEU 380, USA 379, GBR 233, FRA 56, SWE 41, NOR 28, CAN 120, CHE 35, NLD 325, ESP 175, ITA 315, JPN 462, AUS 549, IND 713, CHN 582, BRA 98, SGP 408, GLOBAL 475 fallback).
- Method: **CORRECT** — these are Scope-2 location-based grid emission factors in the GHG Protocol sense (gCO2eq/kWh), used as activity × factor.
- **FINDING (currency/accuracy, severity MINOR-to-MODERATE — "stale reference data", not a formula bug):** these are static hard-coded values that reflect roughly 2021-2022 annual grid averages. Several are now stale as grids decarbonize — e.g. GBR 233 is close to the current ~200-230 but has trended down; DEU 380 / NLD 325 / ITA 315 / JPN 462 / CHN 582 / IND 713 / AUS 549 are broadly consistent with early-2020s Ember/IEA annual averages but individual years now differ (e.g. DE has fallen toward ~350-380; GBR toward ~200-230). They are NOT updated to the latest IPCC AR6/Ember year and are not sourced/year-stamped in the code.
- MITIGATIONS (why this is not a severe bug): (a) the CarbonTracker accepts an explicit grid_intensity_g_per_kwh override (line 47-51) so callers can supply a current, region-correct factor; (b) the country factors are configurable and the GLOBAL fallback (475) is used for unmapped ISO codes rather than a wrong country value; (c) when codecarbon is available it supplies its own, more current factors, overriding these.
- RECOMMENDATION: stamp the factors with a source + reference year (e.g. "Ember 2023" / "IPCC AR6") and/or refresh them, and document the override path. Severity: MINOR (documented estimates, override exists) to MODERATE if carbon accounting claims regulatory-grade accuracy — they are presented as estimates ("modeled_estimate" energy_source), which is honest.

## Ordering / integrity
- start(): record wall clock + cumulative cpu_times baseline. stop(): recompute cpu_times, derive utilization, power, energy, emissions; then optionally override with codecarbon. **OK** — cpu_time delta (not absolute) is used, so background CPU between runs is attributed correctly. duration floored at 1e-6 to avoid div-by-zero. **OK**.
- Disabled tracker returns an "unmeasured" report (does not fabricate numbers). **OK** — honest.

## Summary
- Energy/emission FORMULAS are correct (GHG Protocol Scope-2 location-based: energy = IT power × PUE × time; emissions = energy × grid factor). CPU/RAM power models are standard disclosed approximations. GPU attribution is honest (telemetry-only). codecarbon override is correct.
- The only substantive finding is the carbon grid-intensity table being STATIC and not year/source-stamped (roughly 2021-2022 values), which is a data-currency issue (MINOR-to-MODERATE) rather than a formula error, and is mitigated by the explicit grid_intensity override and the codecarbon backend. Recommended: add source+year metadata and refresh, or always prefer codecarbon/current Ember factors.
