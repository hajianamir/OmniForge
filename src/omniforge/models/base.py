"""Unified sklearn-compatible BaseOmniForgeModel contract with metadata, carbon tracking, and serialization."""

from __future__ import annotations

import hashlib
import hmac
import inspect
import io
import json
import os
import tempfile
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils import ClassifierTags, RegressorTags, Tags

from omniforge.core.carbon import CarbonTracker
from omniforge.core.constants import DEFAULT_RANDOM_SEED
from omniforge.core.exceptions import (
    DependencyMissingError,
    ModelNotFittedError,
    ModelSerializationError,
    ModelTrainingError,
    SecurityError,
)
from omniforge.core.logging import get_logger
from omniforge.core.security import ArtifactSigner, EncryptionManager, safe_joblib_load_bytes
from omniforge.core.types import ModelMetadata, TaskType
from omniforge.core.utils import model_supports_class_probabilities, set_global_seed

_MODEL_HMAC_CONTEXT = b"omniforge:model:v1"

logger = get_logger(__name__)


class BaseOmniForgeModel(ABC):
    """Abstract base contract implemented by every supervised, unsupervised, and deep OmniForge model.

    Provides:
        - Scikit-learn compatible ``fit`` / ``predict`` / ``predict_proba`` / ``score`` API.
        - Automatic global seeding, timing, and carbon footprint measurement on every ``fit``.
        - Rich :class:`ModelMetadata` tracking hyperparameters, schema, metrics, and lineage.
        - Atomic ``save`` / ``load`` with SHA-256 artifact checksums and optional encryption at rest.
    """

    model_family: str = "generic"
    framework: str = "uap"

    def __init__(
        self,
        *,
        name: str | None = None,
        task_type: TaskType = TaskType.BINARY_CLASSIFICATION,
        random_seed: int = DEFAULT_RANDOM_SEED,
        track_carbon: bool = True,
        country_iso: str = "DEU",
        **hyperparameters: Any,
    ) -> None:
        self.name = name or self.__class__.__name__
        self.task_type = task_type
        self.random_seed = random_seed
        self.track_carbon = track_carbon
        self.country_iso = country_iso
        self.hyperparameters: dict[str, Any] = dict(hyperparameters)
        self.is_fitted_: bool = False
        self.feature_names_: list[str] = []
        self.classes_: np.ndarray | None = None
        self.metadata_: ModelMetadata = ModelMetadata(
            name=self.name,
            model_family=self.model_family,
            task_type=self.task_type,
            framework=self.framework,
            hyperparameters=self.hyperparameters,
            random_seed=self.random_seed,
        )

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray | None = None, **kwargs: Any) -> BaseOmniForgeModel:
        """Fit the model while recording metadata, timing, and carbon emissions."""
        set_global_seed(self.random_seed)
        X_arr, feat_names = self._prepare_X(X, fitting=True)
        y_arr = None if y is None else np.asarray(y)

        if y_arr is not None and self.task_type in (
            TaskType.BINARY_CLASSIFICATION,
            TaskType.MULTICLASS_CLASSIFICATION,
        ):
            self.classes_ = np.unique(y_arr)
            if len(self.classes_) > 2:
                self.task_type = TaskType.MULTICLASS_CLASSIFICATION

        start = time.perf_counter()
        try:
            with CarbonTracker(
                f"train:{self.name}",
                country_iso=self.country_iso,
                enabled=self.track_carbon,
            ) as tracker:
                self._fit(X_arr, y_arr, **kwargs)
        except DependencyMissingError:
            raise
        except Exception as exc:
            raise ModelTrainingError(
                f"Training failed for model '{self.name}' ({self.model_family}).",
                context={"n_samples": X_arr.shape[0], "n_features": X_arr.shape[1]},
                suggestions=["Verify input feature scaling, missing values, and target alignment."],
                cause=exc,
            ) from exc

        elapsed = time.perf_counter() - start
        self.is_fitted_ = True
        self.n_features_in_ = X_arr.shape[1]
        self.feature_names_ = feat_names
        self.metadata_.task_type = self.task_type
        self.metadata_.feature_names = feat_names
        self.metadata_.classes = self.classes_.tolist() if self.classes_ is not None else []
        self.metadata_.training_rows = int(X_arr.shape[0])
        self.metadata_.training_features = int(X_arr.shape[1])
        self.metadata_.training_duration_seconds = round(elapsed, 6)
        self.metadata_.carbon_report = tracker.report
        logger.info(
            "model_fitted",
            model=self.name,
            family=self.model_family,
            rows=X_arr.shape[0],
            features=X_arr.shape[1],
            duration_s=round(elapsed, 4),
        )
        return self

    def predict(self, X: pd.DataFrame | np.ndarray, **kwargs: Any) -> np.ndarray:
        """Generate predictions after ensuring the model has been fitted."""
        self._check_is_fitted()
        X_arr, _ = self._prepare_X(X, fitting=False)
        return np.asarray(self._predict(X_arr, **kwargs))

    def predict_proba(self, X: pd.DataFrame | np.ndarray, **kwargs: Any) -> np.ndarray:
        """Predict class probabilities for classification models."""
        self._check_is_fitted()
        X_arr, _ = self._prepare_X(X, fitting=False)
        return np.asarray(self._predict_proba(X_arr, **kwargs), dtype=float)

    @property
    def supports_class_probabilities(self) -> bool:
        """Whether the model supplies probabilities beyond the legacy hard-label fallback."""
        return (
            type(self).predict_proba is not BaseOmniForgeModel.predict_proba
            or type(self)._predict_proba is not BaseOmniForgeModel._predict_proba
        )

    def score(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> float:
        """Compute default scikit-learn compatible score (accuracy or R^2)."""
        preds = self.predict(X)
        y_arr = np.asarray(y)
        if self.task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION):
            return float(accuracy_score(y_arr, preds))
        return float(r2_score(y_arr, preds))

    def get_feature_importance(self) -> dict[str, float]:
        """Return feature importances if exposed by the underlying estimator."""
        self._check_is_fitted()
        return {}

    def __sklearn_tags__(self) -> Tags:
        tags = BaseEstimator.__sklearn_tags__(self)
        if self.task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION):
            tags.estimator_type = "classifier"
            tags.classifier_tags = ClassifierTags()
        elif self.task_type == TaskType.REGRESSION:
            tags.estimator_type = "regressor"
            tags.regressor_tags = RegressorTags()
        tags.target_tags.required = tags.estimator_type is not None
        tags.input_tags.allow_nan = True
        return tags

    def __sklearn_is_fitted__(self) -> bool:
        return self.is_fitted_

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return constructor arguments with their original values."""
        signature = inspect.signature(type(self))
        params = {
            "task_type": self.task_type, "random_seed": self.random_seed,
            "track_carbon": self.track_carbon, "country_iso": self.country_iso,
            **self.hyperparameters,
        }
        requested = getattr(self, "_constructor_params", {})
        if "task_type" not in signature.parameters:
            params.pop("task_type", None)
        for key, arg in signature.parameters.items():
            if arg.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
                continue
            if key in requested:
                params[key] = requested[key]
            elif key not in params and hasattr(self, key):
                params[key] = getattr(self, key)
        if not any(arg.kind == inspect.Parameter.VAR_KEYWORD for arg in signature.parameters.values()):
            params = {k: v for k, v in params.items() if k in signature.parameters}
        if deep:
            for key, value in tuple(params.items()):
                if hasattr(value, "get_params") and not isinstance(value, type):
                    params.update({f"{key}__{k}": v for k, v in value.get_params().items()})
        return params

    def set_params(self, **params: Any) -> BaseOmniForgeModel:
        """Reconstruct effective configuration and discard the previous fit on parameter changes."""
        if not params:
            return self
        from sklearn.base import clone

        constructor = self.get_params(deep=False)
        nested: dict[str, dict[str, Any]] = {}
        for key, value in params.items():
            name, delimiter, child = key.partition("__")
            if name not in constructor:
                raise ModelTrainingError(f"Unsupported model parameter '{name}'.")
            if delimiter:
                nested.setdefault(name, {})[child] = value
            else:
                constructor[name] = value
        for name, changes in nested.items():
            estimator = constructor[name]
            if not hasattr(estimator, "set_params"):
                raise ModelTrainingError(f"Model parameter '{name}' does not support nested settings.")
            constructor[name] = clone(estimator).set_params(**changes)
        replacement = type(self)(**constructor)
        self.__dict__.clear()
        self.__dict__.update(replacement.__dict__)
        return self

    @staticmethod
    def _write_temp_fsync(parent: Path, prefix: str, payload: bytes) -> Path:
        """Write ``payload`` to a mode-0600 sibling temporary file and ``fsync`` before return."""
        fd, raw_name = tempfile.mkstemp(dir=str(parent), prefix=prefix, suffix=".tmp")
        tmp_path = Path(raw_name)
        closed = False
        try:
            view = memoryview(payload)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
            os.close(fd)
            closed = True
            return tmp_path
        except Exception:
            if not closed:
                try:
                    os.close(fd)
                except OSError:
                    pass
            tmp_path.unlink(missing_ok=True)
            raise

    def save(
        self,
        path: str | Path,
        *,
        encrypt: bool = False,
        encryption_key: str | bytes | None = None,
    ) -> Path:
        """Persist model artifact to disk with SHA-256 checksum, HMAC-SHA256 signature, and optional AES-256-GCM encryption.

        Serializes into memory so plaintext never touches disk during encrypted saves,
        stages ``fsync``-ed temporary sibling files, and swaps them atomically via
        :func:`os.replace` so failed or interrupted saves never leave torn artifacts.
        """
        self._check_is_fitted()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        meta_path = target.with_suffix(target.suffix + ".meta.json")
        prev_checksum = self.metadata_.artifact_checksum
        prev_meta_bytes = meta_path.read_bytes() if meta_path.is_file() else None
        tmp_artifact: Path | None = None
        tmp_meta: Path | None = None
        meta_replaced = False
        try:
            buf = io.BytesIO()
            joblib.dump(self, buf)
            raw_bytes = buf.getvalue()
            persisted_bytes = (
                EncryptionManager(encryption_key).encrypt_bytes(raw_bytes)
                if encrypt
                else raw_bytes
            )
            checksum = hashlib.sha256(persisted_bytes).hexdigest()
            hmac_sig = ArtifactSigner().sign_bytes(persisted_bytes, context=_MODEL_HMAC_CONTEXT)

            self.metadata_.artifact_checksum = checksum
            meta_dict = self.metadata_.model_dump(mode="json")
            meta_dict["artifact_hmac_sha256"] = hmac_sig
            meta_bytes = json.dumps(meta_dict, indent=2).encode("utf-8")

            tmp_artifact = self._write_temp_fsync(target.parent, f".{target.name}.", persisted_bytes)
            tmp_meta = self._write_temp_fsync(target.parent, f".{meta_path.name}.", meta_bytes)

            os.replace(tmp_meta, meta_path)
            tmp_meta = None
            meta_replaced = True

            os.replace(tmp_artifact, target)
            tmp_artifact = None
            return target
        except Exception as exc:
            self.metadata_.artifact_checksum = prev_checksum
            if meta_replaced:
                try:
                    if prev_meta_bytes is not None:
                        rollback_tmp = self._write_temp_fsync(
                            target.parent, f".{meta_path.name}.rollback.", prev_meta_bytes
                        )
                        os.replace(rollback_tmp, meta_path)
                    else:
                        meta_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise ModelSerializationError(
                f"Failed to serialize model '{self.name}' to '{target}'.", cause=exc
            ) from exc
        finally:
            if tmp_artifact is not None:
                tmp_artifact.unlink(missing_ok=True)
            if tmp_meta is not None:
                tmp_meta.unlink(missing_ok=True)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        encrypted: bool = False,
        encryption_key: str | bytes | None = None,
        require_signature: bool = True,
        expected_artifact_checksum: str | None = None,
    ) -> BaseOmniForgeModel:
        """Verify HMAC-SHA256 signature and safely load a serialized OmniForge model from disk."""
        src = Path(path)
        if not src.exists():
            raise ModelSerializationError(f"Model artifact not found: {src}")
        try:
            raw_bytes = src.read_bytes()
            checksum = hashlib.sha256(raw_bytes).hexdigest()
            if expected_artifact_checksum is not None and not hmac.compare_digest(checksum, expected_artifact_checksum):
                raise SecurityError("The model artifact does not match the registered checksum.")
            if require_signature:
                meta_path = src.with_suffix(src.suffix + ".meta.json")
                if not meta_path.is_file():
                    raise SecurityError(
                        f"Missing metadata signature file '{meta_path.name}' for model artifact '{src.name}'. "
                        "Refusing to deserialize unsigned model artifact."
                    )
                meta_payload = json.loads(meta_path.read_text(encoding="utf-8"))
                expected_hmac = str(meta_payload.get("artifact_hmac_sha256") or "")
                if not ArtifactSigner().verify_bytes(raw_bytes, expected_hmac, context=_MODEL_HMAC_CONTEXT):
                    raise SecurityError(
                        f"Model artifact '{src.name}' failed HMAC-SHA256 signature verification."
                    )
                expected_checksum = str(meta_payload.get("artifact_checksum") or "")
                if expected_checksum and not hmac.compare_digest(
                    checksum, expected_checksum
                ):
                    raise SecurityError(
                        f"Model artifact '{src.name}' failed SHA-256 checksum verification."
                    )
            if encrypted:
                enc = EncryptionManager(encryption_key)
                payload_bytes = enc.decrypt_bytes(raw_bytes)
            else:
                payload_bytes = raw_bytes
            loaded = safe_joblib_load_bytes(payload_bytes, filename=src.name)
            if not isinstance(loaded, BaseOmniForgeModel):
                raise ModelSerializationError(f"Loaded artifact is not a BaseOmniForgeModel: {type(loaded).__name__}")
            loaded.metadata_.artifact_checksum = checksum
            return loaded
        except (ModelSerializationError, SecurityError):
            raise
        except Exception as exc:
            raise ModelSerializationError(f"Failed to load model artifact '{src}'.", cause=exc) from exc

    def _check_is_fitted(self) -> None:
        if not self.is_fitted_:
            raise ModelNotFittedError(
                f"Model '{self.name}' has not been fitted yet. Call .fit(X, y) first."
            )

    def _prepare_X(
        self, X: pd.DataFrame | np.ndarray, *, fitting: bool
    ) -> tuple[np.ndarray, list[str]]:
        if isinstance(X, pd.DataFrame):
            df = X.copy()
            df.columns = df.columns.map(str)
            if fitting:
                self._categorical_missing_v2 = True
                self._cat_columns_ = [
                    str(c) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])
                ]
                self._cat_mappings_: dict[str, dict[str, int]] = {}
                for col in self._cat_columns_:
                    observed = df[col].dropna().astype(str)
                    self._cat_mappings_[col] = {cat: idx for idx, cat in enumerate(sorted(observed.unique()))}
            for col in getattr(self, "_cat_columns_", []):
                if col in df.columns:
                    mapping = getattr(self, "_cat_mappings_", {}).get(col, {})
                    if getattr(self, "_categorical_missing_v2", False):
                        # Unknown categories and missing values retain distinct codes.
                        observed = df[col].notna()
                        encoded = df[col].astype("string").map(mapping).fillna(-1).astype(float)
                        df[col] = encoded.where(observed, -2.0)
                    else:
                        # Preserve the original representation for previously persisted fits.
                        df[col] = df[col].astype(str).fillna("MISSING").map(mapping).fillna(-1).astype(float)
                elif not fitting and getattr(self, "_categorical_missing_v2", False):
                    df[col] = -2.0
            if not fitting and self.feature_names_:
                for req in self.feature_names_:
                    if req not in df.columns:
                        df[req] = getattr(self, "_num_medians_", {}).get(req, 0.0)
                df = df[self.feature_names_]
            feat_names = [str(c) for c in df.columns]
            num_df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            if fitting:
                self._num_medians_: dict[str, float] = {
                    str(c): (float(num_df[c].median()) if num_df[c].notna().any() else 0.0)
                    for c in num_df.columns
                }
            med_map = getattr(self, "_num_medians_", {})
            for col in num_df.columns:
                if num_df[col].isna().any():
                    num_df[col] = num_df[col].fillna(med_map.get(str(col), 0.0))
            arr = num_df.to_numpy(dtype=np.float64)
            return arr, feat_names

        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        if fitting:
            col_meds = np.nanmedian(arr, axis=0)
            self._arr_medians_ = np.where(np.isfinite(col_meds), col_meds, 0.0)
        meds = getattr(self, "_arr_medians_", None)
        if np.isnan(arr).any():
            if meds is not None and len(meds) == arr.shape[1]:
                inds = np.where(np.isnan(arr))
                arr = arr.copy()
                arr[inds] = np.take(meds, inds[1])
            else:
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        feat_names = (
            self.feature_names_
            if (not fitting and self.feature_names_ and len(self.feature_names_) == arr.shape[1])
            else [f"f_{i}" for i in range(arr.shape[1])]
        )
        return arr, feat_names

    @abstractmethod
    def _fit(self, X: np.ndarray, y: np.ndarray | None, **kwargs: Any) -> None:
        """Internal model fitting implementation."""

    @abstractmethod
    def _predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Internal prediction implementation."""

    def _predict_proba(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Default probability projection from discrete predictions when native probabilities are unavailable."""
        return self._probabilities_from_predictions(self._predict(X, **kwargs))

    def _probabilities_from_predictions(self, preds: np.ndarray) -> np.ndarray:
        classes = self.classes_ if self.classes_ is not None else np.unique(preds)
        proba = np.zeros((len(preds), len(classes)), dtype=float)
        for idx, cls_val in enumerate(classes):
            proba[:, idx] = (preds == cls_val).astype(float)
        return proba


class SklearnEstimatorAdapter(BaseOmniForgeModel):
    """BaseOmniForgeModel wrapper for fitted scikit-learn estimators (enabling signed Registry & Serving)."""

    model_family = "sklearn_adapter"
    framework = "sklearn"

    @property
    def estimator(self) -> Any:
        return self._estimator

    @property
    def supports_class_probabilities(self) -> bool:
        return model_supports_class_probabilities(self._estimator)

    def __init__(
        self,
        estimator: Any,
        *,
        name: str | None = None,
        task_type: TaskType | None = None,
    ) -> None:
        from sklearn.exceptions import NotFittedError
        from sklearn.utils import get_tags
        from sklearn.utils.validation import check_is_fitted

        self._constructor_params = {"estimator": estimator, "name": name, "task_type": task_type}
        classes = getattr(estimator, "classes_", None)
        if task_type is None:
            if classes is not None:
                task_type = TaskType.BINARY_CLASSIFICATION if len(classes) <= 2 else TaskType.MULTICLASS_CLASSIFICATION
            else:
                task_type = TaskType.BINARY_CLASSIFICATION if get_tags(estimator).estimator_type == "classifier" else TaskType.REGRESSION
        super().__init__(name=name or type(estimator).__name__, task_type=task_type, track_carbon=False)
        self._estimator = estimator
        try:
            check_is_fitted(estimator)
            self.is_fitted_ = True
        except (NotFittedError, TypeError):
            # Some external estimator adapters publish classes or schema without
            # implementing sklearn validation. Preserve their fitted protocol.
            self.is_fitted_ = classes is not None or hasattr(estimator, "feature_names_in_")
        self._sync_fitted_metadata()

    def _sync_fitted_metadata(self) -> None:
        names = getattr(self._estimator, "feature_names_in_", None)
        self.feature_names_ = [str(name) for name in names] if names is not None else []
        self.metadata_.feature_names = list(self.feature_names_)
        classes = getattr(self._estimator, "classes_", None)
        self.classes_ = np.asarray(classes) if classes is not None else None
        self.metadata_.classes = self.classes_.tolist() if self.classes_ is not None else []
        n_features = getattr(self._estimator, "n_features_in_", None)
        if n_features is not None:
            self.n_features_in_ = int(n_features)
            self.metadata_.training_features = self.n_features_in_

    def _to_est_input(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        names = getattr(self._estimator, "feature_names_in_", None)
        if names is None:
            return X
        if isinstance(X, pd.DataFrame):
            # Serving canaries may use the same named features in a different order.
            if X.columns.is_unique and len(X.columns) == len(names) and set(X.columns) == set(names):
                return X.loc[:, names]
        elif X.ndim == 2 and X.shape[1] == len(names):
            return pd.DataFrame(X, columns=names)
        return X

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray | None = None, **kwargs: Any
    ) -> SklearnEstimatorAdapter:
        """Fit on native inputs so the wrapped pipeline owns preprocessing."""
        self.is_fitted_ = False
        start = time.perf_counter()
        try:
            self._fit(X, y, **kwargs)
        except Exception as exc:
            raise ModelTrainingError(
                f"Training failed for model '{self.name}' ({self.model_family}).",
                suggestions=["Verify the wrapped estimator's input and target requirements."],
            ) from exc
        self._sync_fitted_metadata()
        if getattr(self, "_constructor_params", {}).get("task_type") is None and self.classes_ is not None:
            self.task_type = (
                TaskType.BINARY_CLASSIFICATION if len(self.classes_) <= 2 else TaskType.MULTICLASS_CLASSIFICATION
            )
        self.metadata_.task_type = self.task_type
        self.metadata_.training_rows = len(X)
        self.metadata_.training_duration_seconds = round(time.perf_counter() - start, 6)
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame | np.ndarray, **kwargs: Any) -> np.ndarray:
        self._check_is_fitted()
        return self._predict(X, **kwargs)

    def predict_proba(self, X: pd.DataFrame | np.ndarray, **kwargs: Any) -> np.ndarray:
        self._check_is_fitted()
        return self._predict_proba(X, **kwargs)

    def _fit(
        self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray | None, **kwargs: Any
    ) -> None:
        self._estimator.fit(X, y, **kwargs)

    def _predict(self, X: pd.DataFrame | np.ndarray, **kwargs: Any) -> np.ndarray:
        return np.asarray(self._estimator.predict(self._to_est_input(X), **kwargs))

    def _predict_proba(self, X: pd.DataFrame | np.ndarray, **kwargs: Any) -> np.ndarray:
        if hasattr(self._estimator, "predict_proba"):
            return np.asarray(self._estimator.predict_proba(self._to_est_input(X), **kwargs), dtype=float)
        return self._probabilities_from_predictions(self._predict(X, **kwargs))

