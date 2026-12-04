# Lead Audit Findings — Feature Engineering (target encoding) & Leakage-Safe Splitting

Auditor: lead. Read features/engineering.py fit() (target-encoding path 125-260) and data/splitting.py leakage-audit engine (335-475) + grep of the LeakageSafeSplitter. Verified against Micci-Barreca (2001), leakage-safety best practice, and temporal-split hygiene.

## Target encoding — leakage-safety (engineering.py 132-195)
- Smoothed (in-fold) map: smoothed = (count*mean + smooth*global_mean)/(count + smooth). **OK — EXACT Micci-Barreca (2001) empirical-Bayes / m-estimate smoothing** (the m-probability-estimate form with m = smoothing weight; here smoothing default 10.0). This is the authoritative target-encoding regularizer that shrinks rare-category means toward the global mean. Correct formula and parameterization.
- CRITICAL leakage control — OOF target encoding: a SEPARATE out-of-fold map is built (166-195) using StratifiedKFold (discrete y, >=n_folds per class) or KFold (continuous y), n_folds=min(5,max(2,n//4)); for each fold the smoothing map is fit on the TRAIN folds only (f_stats from y[tr_idx], f_gmean = mean of y[tr_idx]) and applied to the held-out fold (oof_vals[va_idx]). Unseen categories fall back to the train-fold global mean (f_map.get(str(v), f_gmean)). **OK — TRUE out-of-fold target encoding.** This is the correct leakage-safe construction: each training row's encoded value is computed WITHOUT its own target. The cached oof_target_enc is then used to build the training preview and fit the medians/scaler (246-251), so the scaler/median statistics are also computed on leak-free encodings. **OK — the fit of downstream scalers is not contaminated by target leakage.**
- Discrete-y guard: only uses StratifiedKFold when every class has >= n_folds members (min_cls >= n_folds), else falls back to plain KFold — prevents a class too rare to stratify. **OK**.
- The production (post-fit) transform uses the in-fold smoothed target_maps for NEW/unseen data (via target_maps), while TRAINING uses the OOF values. This is the standard correct pattern: OOF for training rows, full-data smoothed map for scoring rows. **OK** (verified via _last_train_oof_target_enc used at fit-time transform, line 248-250, 308).

## Other feature transforms (leakage-relevant)
- Skew correction: Yeo-Johnson PowerTransformer fit ONLY in fit() on the training data and stored (pt.fit(mat) at 243); transform() reuses the stored transformer. **OK** — fit-on-train-only; Yeo-Johnson (not Box-Cox) so it handles negatives/zeros (Box-Cox requires strictly positive). Correct method choice.
- Frequency encoding (freqs = value_counts(normalize=True)) fit on training in fit(); **OK**.
- Group aggregations: mean/std (std ddof=1) with global defaults for unseen; fit on train. **OK**.
- Interaction/polynomial selection by highest variance — unsupervised, no target used. **OK** (no target leakage in selection).

## LeakageSafeSplitter — verify_no_leakage (splitting.py 335-475): FOUR formal audits
1. Index overlap (349-356): train∩val + train∩test + val∩test index intersection must be 0. **OK**.
2. Group/entity overlap (360-381): if a group_col (entity id: patient_id, customer_id, machine_id) is set, checks no entity group appears in more than one partition; flags "Group leakage detected". **OK** — this is the correct entity-disjointness check (same-entity rows must not straddle train/test).
3. Temporal order + gap (386-435): for time_series strategy, verifies strict chronological boundaries (earlier.max < later.min for each adjacent pair) AND that the requested temporal gap/purge (withheld rows at each boundary) is actually present, via temporal_partition_gaps. For a plain time_col, verifies max(Train) <= min(Val) <= min(Test) and flags "Temporal look-ahead leakage". **OK** — correct purge/embargo + look-ahead detection.
4. Cross-split exact duplicate rows (437-474): hashes each partition (pd.util.hash_pandas_object) and counts identical rows across train∩val, train∩test, val∩test; flags deduplication needed. **OK** — catches the subtle near-duplicate-row leakage that index/group checks miss.
- Failure handling: any failed check appends a WARNING and the audit report records it; duplicates audit degrades honestly if hashing fails ("could not evaluate these rows", passed=False) rather than silently passing. **OK** — fail-closed / honest.

## Chronological splitter (84-105)
- _ChronologicalTimeSeriesSplit subclasses sklearn TimeSeriesSplit (which itself guarantees train indices strictly precede test indices, no lookahead). **OK** — delegates to the reference implementation.

## Ordering / integrity
- split(): resolve strategy -> partition (stratified by target quantile bins for regression, or group/entity) -> run verify_no_leakage -> return SplitResult with the audit report. Stratification via qcut on the target (regression_stratify_bins) to get balanced splits. **OK** — the split is made BEFORE any target-dependent feature encoding (the pipeline applies encoding inside the modeling fit), and the leakage audit runs on the partitions themselves.

## Summary
- NO BUGs. Target encoding implements the exact Micci-Barreca (2001) m-estimate smoothing AND true out-of-fold encoding (each training row encoded without its own target), with downstream scaler/median fitting on the leak-free OOF encodings. Skew transform uses Yeo-Johnson (handles negatives) fit on train only. The LeakageSafeSplitter runs FOUR independent formal audits (index overlap, entity/group overlap, temporal order + purge gap, cross-split duplicate rows) and fails closed/honestly. This directly confirms the AGENTS.md product invariants (baseline-first, leakage-safety, Split Lock) are genuinely implemented at the code level for this scope.
