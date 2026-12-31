# Registry memory and Studio execution-report verification

Implementation: `87d431ca6938dda03281351d4670673d79388ca1`.
Baseline implementation: `9530c0c351b3169644a53c577fa0b870839cf8f2`.
Environment: Linux x86-64, CPython 3.12.14. These are local cloud-environment
measurements, not native Windows or ARM64 results.

## Reproduced allocation and change

Artifact signing previously constructed `context + separator + payload` before
calling the standard-library HMAC implementation. That temporarily duplicated
the entire serialized model. The implementation now supplies the identical
three byte sequences through successive `update` calls. Key derivation, context,
separator, signature format, comparison, verification ordering, restricted
deserialization, encryption and atomic publication remain unchanged.

The regression test allocates an 8 MiB payload before starting allocation
measurement. Signing and verifying it previously allocated 8,388,965 additional
traced bytes and failed the 1 MiB ceiling. The updated implementation passes.
Nine compatibility cases compare signatures against the existing concatenated
format, including empty/binary payloads and empty or embedded-null contexts.

## Observed-data artifact measurement

The profiler uses the signed random-forest model from the earlier 53,794-row
diamond benchmark. The source artifact is 411,212,095 bytes (about 392 MiB), with
SHA-256 `56db3e6ed176c5effb07a186b65f494b3f219d125e94c0b8355eec149fe0f5b7`.
It loads normally using the original signing keys, predicts 100 observed rows,
registers a staging version in a temporary isolated registry, reloads that signed
artifact, and compares predictions with zero relative tolerance and `1e-9`
absolute tolerance. It also verifies that the source file remains unchanged.
Both runs passed these checks. No source model, registry or signing key was
modified. The temporary registered artifact was 411,212,264 bytes in both runs.

| Operation | Before peak RSS increase | After peak RSS increase |
|---|---:|---:|
| Original signed model load | 1,172.277 MiB | 1,174.406 MiB |
| Unencrypted registration | 787.668 MiB | 395.461 MiB |
| Registered signed model reload | 1,126.438 MiB | 1,131.074 MiB |

Registration's peak RSS increase fell by approximately **392 MiB (49.8%)**.
The remaining roughly artifact-sized increase includes serialization. Loading
and reloading still allocate substantially; this change does not resolve those
allocations or AutoML candidate retention. In particular, these results do not
replace the earlier full-workflow peak-memory measurement.

RSS is sampled every 5 ms and can miss brief peaks. `tracemalloc` runs during each
operation, adds overhead and does not capture all native allocations. These are
single-run observations, not controlled latency comparisons or throughput
guarantees. The operation's initial RSS is subtracted from its sampled maximum;
that number is not total process memory. Raw reports retain both quantities,
timings and traced allocations:

- [Before](benchmarks/registry_memory/before.json)
- [After, on the committed implementation](benchmarks/registry_memory/after.json)

Reproduce with a trusted signed model and its existing key directory:

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python scripts/profile_registry_memory.py \
  --model /path/to/model.joblib --key-dir /path/to/existing/keys \
  --data /path/to/diamonds.csv --target price --output /path/to/new-output
```

The output directory must not already exist. Source data must contain the model's
predictors; the profiler reads at most 100 rows. No key contents or row values are
written to the measurement report.

## Functional verification

- **53 Python tests passed** for signatures, allocation bounds, security,
  encrypted/atomic model saves, audit chains, evidence storage and registry
  monitoring. One existing FastAPI/Starlette deprecation warning remained.
- **64 Python tests passed** for native AutoML execution evidence, modeling,
  caches, report provenance and lifecycle contracts.
- **50 browser regressions passed**, including three new Studio 06 execution
  tests. They verify fallback identities, ensemble members, timing and budget
  disclosure, faithful JSON downloads, narrow-screen keyboard access and explicit
  missing evidence in archived or malformed results.
- The three new browser checks also **passed against the rebuilt packaged SPA**.
  API responses in these browser tests are fixtures; they do not certify every
  live backend path.
- Ruff, mypy across **273 source files**, TypeScript/Vite build and
  `git diff --check` passed.

The whole Python suite and all large-data Studio workflows were not rerun for
this narrow change. Their earlier revision-specific results remain recorded in
the lifecycle and real-data reports. Other export-format disclosures, retained
candidate/deserialization memory, sustained concurrent workloads and native
Windows/ARM64 verification remain open, alongside the lifecycle integrations in
[the implementation status](LIFECYCLE_IMPLEMENTATION_STATUS.md).
