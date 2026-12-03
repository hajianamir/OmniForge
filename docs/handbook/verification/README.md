# Documentation Verification Suite

Independent truthfulness audit of the OmniForge user guide, complete reference, and
mathematics handbook, checked against authoritative reference handbooks/standards
(via web research) AND the actual source implementation.

**Rule applied throughout: the code is authoritative.** Where a document and the
implementation disagree, the implementation wins and the document is recorded as a defect.

## Files

| File | Coverage | Claims | Verdicts |
|---|---|---|---|
| data-and-cleaning-verification.md | Studios 00, 01, 02, 04, 05; reference parts 01-03; user guide 9-10 (data quality, cleaning, clustering, anomaly, mining, EDA, feature selection) | 97 | 78 VERIFIED, 12 IMPRECISE, 1 INCORRECT, 2 CODE-MISMATCH, 1 UNVERIFIABLE |
| math-and-modelling-verification.md | Studios 06-11, 14; reference parts 04-08; user guide 6, 7, 9, 10 (causal inference, portfolio, forecasting, simulation, MPC, drift, supervisory control, fairness) | 52 | 38 VERIFIED, 8 IMPRECISE, 3 INCORRECT, 2 CODE-MISMATCH, 1 UNVERIFIABLE-LITERATURE |
| verification-report.md | Earlier doc-vs-code review (already in repo) | 27 | pre-existing |

## Highest-severity cross-cutting findings

1. **MPC objective contains a fictional "H" matrix** (user_guide.md:684). The code
   (closed_loop.py:5, 203-215) minimises sum ||xhat - r||^2_Q + ||u||^2_R with no output
   matrix in the cost; a reader cannot reproduce the QP from the guide.
2. **Disparate Impact "[0.80, 1.25] = EEOC compliant" is presented as an enforced band**
   (user_guide.md:938, studio-mathematics.md:666-672 & 1289). The code (fairness.py:249, 359)
   computes DI = min/max (<=1 by construction) and enforces ONLY DI < 0.80. The two-sided
   band implies a DI>1.25 block that does not exist. The reference book (parts/05, 00) and
   user_guide.md:365 already state this correctly -- the threshold tables contradict them.
3. **"Python 3.15 Docker containers" is false** (architecture.md:267). docker/Dockerfile
   builds python:3.12-slim; CI tests only 3.12 and 3.13; requires-python is ">=3.12".
4. **Studio 05 "4-Method Consensus" is a weighted mean, not an intersection**
   (studio-mathematics.md:389 vs s05_features.py:204-230).
5. **Threshold compendium conflates the two MAD rules** ("MAD > 3.5" beside "1.5x IQR").
   3.5 belongs to the intake modified-Z screen; the Studio 01 MAD fence fires at t=1.5 on
   the 1.4826-scaled deviation.

## Method / standard of evidence

- External constants were corroborated against authoritative secondary sources actually
  fetched (HTTP 200): NIST/SEMATECH e-Handbook of Statistical Methods, scikit-learn user
  guide and API, Wikipedia reference articles, statsmodels documentation.
- Original research papers are paywalled and were NOT opened; those constants are recorded
  as CORROBORATED, not primary-verified, and no DOI/page/quote was invented.
- Where a source was genuinely unreachable (ISO/IEC 25012 on iso.org -> HTTP 403, and the
  ISO 25012 Wikipedia page -> 404) this is stated explicitly and the claim is marked
  UNVERIFIABLE rather than asserted.
- Independent numerical checks were run for: the 0.6745 / 1.4826 consistency pair, the
  normal-approximation power/sample-size arithmetic, and the Spearman<->Gaussian copula
  relation (Monte Carlo, ~3 dp agreement).
