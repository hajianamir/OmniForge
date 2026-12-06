"""Governed data semantics: versioned metrics, contracts, pushdown, and lineage.

The package is deliberately split by concern so that a caller can depend on exactly the
guarantee it needs:

* :mod:`omniforge.semantics.metrics` — versioned metric definitions and their deterministic
  evidence digests.
* :mod:`omniforge.semantics.engines` — real pandas/DuckDB/Polars pushdown plus the
  cross-engine parity assertion.
* :mod:`omniforge.semantics.contracts` — enforceable data contracts with an explicit
  breaking/non-breaking change matrix.
* :mod:`omniforge.semantics.lineage` — content-addressed lineage with transitive
  invalidation.

Schema compatibility and lineage invalidation are separate guarantees and are not implied by
registering a metric: see the individual modules for what each one does and does not prove.
"""

from omniforge.semantics.contracts import (
    ColumnRole,
    CompatibilityMatrix,
    CompatibilityVerdict,
    ContractEnforcement,
    ContractViolationError,
    DataContract,
    SchemaChange,
    SchemaChangeKind,
    column_role,
    contract_digest,
    enforce_contract,
    evaluate_schema_change,
    register_contract,
)
from omniforge.semantics.engines import (
    MetricEngine,
    MetricExecutionError,
    UnsupportedPushdownError,
    assert_engine_parity,
    execute_metric,
    parse_predicate,
)
from omniforge.semantics.lineage import (
    InvalidationResult,
    LineageCycleError,
    LineageEdge,
    LineageError,
    LineageGraph,
    LineageNode,
    NodeKind,
)
from omniforge.semantics.metrics import (
    AggregateKind,
    MetricColumn,
    MetricDefinitionError,
    MetricEvidence,
    MetricResult,
    MetricVersion,
    MetricVersionConflictError,
    NullPolicy,
    SemanticMetricRegistry,
)
from omniforge.semantics.replay import (
    EnvelopeMismatchError,
    ExecutionEnvelope,
    RecordedRun,
    ReplayError,
    ReplayOutcome,
    ReplayStatus,
    ResultMismatchError,
    canonical_form,
    record,
    replay,
    result_digest,
    thread_environment,
)

__all__ = [
    "AggregateKind",
    "ColumnRole",
    "CompatibilityMatrix",
    "CompatibilityVerdict",
    "ContractEnforcement",
    "ContractViolationError",
    "DataContract",
    "EnvelopeMismatchError",
    "ExecutionEnvelope",
    "InvalidationResult",
    "LineageCycleError",
    "LineageEdge",
    "LineageError",
    "LineageGraph",
    "LineageNode",
    "NodeKind",
    "MetricColumn",
    "MetricDefinitionError",
    "MetricEngine",
    "MetricEvidence",
    "MetricExecutionError",
    "MetricResult",
    "MetricVersion",
    "MetricVersionConflictError",
    "NullPolicy",
    "RecordedRun",
    "ReplayError",
    "ReplayOutcome",
    "ReplayStatus",
    "ResultMismatchError",
    "SchemaChange",
    "SchemaChangeKind",
    "SemanticMetricRegistry",
    "UnsupportedPushdownError",
    "assert_engine_parity",
    "canonical_form",
    "column_role",
    "contract_digest",
    "enforce_contract",
    "evaluate_schema_change",
    "execute_metric",
    "parse_predicate",
    "record",
    "register_contract",
    "replay",
    "result_digest",
    "thread_environment",
]
