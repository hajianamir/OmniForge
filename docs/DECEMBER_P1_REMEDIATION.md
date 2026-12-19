# December audit P1 remediation

## Privacy and exported data

- **F-07** The DataFrame guard scans object, mixed, categorical, string and integer columns. Card matches require a Luhn checksum and IPv4 octets must be valid. Columns with pseudonymized values are converted to object dtype. Preserve identifiers as strings on ingestion because numeric conversion can remove leading zeros and floating point conversion can lose digits.
- **F-08** The sequential ledger adds exact rational representations of the declared decimal epsilon and delta amounts. Delta cannot borrow rounding tolerance from epsilon. The Gaussian profile evaluates the second term using the log CDF and calibration returns the feasible ratio. Shared ledger access still needs caller synchronization.
- **F-17** Numeric generalization rejects nonfinite values and unrepresentable boundaries. The release replaces the source index with a fresh range. Explicit identifier columns still need review before release.
- **F-22** A nonpositive audit read limit returns no events. Spreadsheet exports quote additional leading control characters. Tenant IDs consisting of lowercase letters and digits separated by single hyphens retain their uppercase underscore suffix. Other IDs use `ID__` followed by uppercase hexadecimal SHA-256 of the UTF-8 identifier. **Before upgrading**, migrate noncanonical tenant salts using the exact ID keys in `OMNIFORGE_PSEUDONYM_SALTS` or the new per-tenant suffix. Preserve the prior secret where continuity is required. Review any previous collisions separately. Development keyfiles use the same new suffix.

## Statistical and engineering contracts

- **F-11** Significance-adjusted sensitivity uses the critical t quantile and denominator with one fewer residual degree of freedom. Both DiD indicators must be binary. Clustered DiD retains CR1 for existing intervals and exposes CR1S separately through `std_error_cr1s` when estimable. Propensity matching uses raw scores, shares weight equally across nearest donors and accounts for fractional reuse. The standard error still omits the estimated-propensity correction.
- **F-12** Pareto selection excludes rows without a usable finite primary metric for either optimization direction. If every row is invalid the result is empty.
- **F-13** Adaptive empirical coverage and mean width use all returned intervals. The theoretical error bound applies to `formal_set_coverage` only. Singleton Mondrian groups receive the same insufficient-calibration handling as other small groups. Nested validation accepts `random_seed` and `n_estimators`.
- **F-14** Strategy metrics and period count stop at and include ruin. The buy-and-hold benchmark retains the full supplied price horizon. A single-period history retains the metrics library's zero convention for undefined sample volatility and Sharpe ratio.
- **F-15** CSCV rejects nonfinite strategy returns and restricts the requested partition count to integers from 4 through 16. Odd counts round up to the next even number. The maximum is 12,870 combinations.
- **F-16** The fairness monitor rejects negative implied true negatives. Omitted positive counts leave true-positive rates untestable. Default maturity requires 95% label coverage, matching the monitor default.
- **F-20** Declared clocks must be present, complete and non-Boolean. Adjacent time partitions must be strictly separated.

## Notebook and HTTP behavior

- **F-10** SQL classification handles comments and quoted tokens in one pass. Restricted functions include dynamic queries and engine introspection. DuckDB execution errors surface as sanitized notebook errors. External access remains disabled independently at the connection.
- **F-18** CORS handles preflights outside the rate and size limits. Allowed origins receive CORS headers on 413 and 429 responses.

Regression cases live in `tests/unit/test_december_p1_integrity.py`. The notebook tests inspect the engine setting through the internal connection and separately assert that cells cannot read that setting. Selection-only fairness fixtures omit unavailable positive counts.
