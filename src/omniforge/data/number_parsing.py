"""Strict number parsing for delimited-file imports."""

from __future__ import annotations

import io
import re
from typing import Literal

import numpy as np
import pandas as pd

from omniforge.core.exceptions import DataIngestionError

NumberConvention = Literal["dot_decimal", "dot_decimal_comma_group", "comma_decimal", "comma_decimal_dot_group"]
Delimiter = Literal["file_default", "comma", "semicolon", "tab"]

_CONVENTIONS: dict[NumberConvention, tuple[str, str | None]] = {
    "dot_decimal": (".", None),
    "dot_decimal_comma_group": (".", ","),
    "comma_decimal": (",", None),
    "comma_decimal_dot_group": (",", "."),
}
_DELIMITERS = {"comma": ",", "semicolon": ";", "tab": "\t"}
_UNRESOLVED_ATTR = "omniforge.unresolved_number_columns"
_PUNCTUATED_NUMBER = r"[+-]?[\$€£¥₹]?\s*(?=[\d.,]*\d)(?=[\d.,]*[.,])[\d.,]+(?:[eE][+-]?\d+)?\s*%?"
_COMMA_NUMBER = r"[+-]?[\$€£¥₹]?\s*(?=[\d.,]*\d)(?=[\d.,]*,)[\d.,]+(?:[eE][+-]?\d+)?\s*%?"


def unresolved_comma_numbers(series: pd.Series) -> pd.Series:
    """Flag numeral-like text containing a comma with no declared interpretation."""
    return series.astype("string").str.strip().str.fullmatch(_COMMA_NUMBER, na=False)


def has_padded_integer_text(series: pd.Series) -> bool:
    """Prevent type inference from stripping significant leading zeros from identifiers."""
    return bool(series.astype("string").str.strip().str.fullmatch(r"0[0-9]+", na=False).any())


def unresolved_number_columns(frame: pd.DataFrame) -> list[str]:
    """Return columns preserved by the selected import convention."""
    return [name for name in frame.attrs.get(_UNRESOLVED_ATTR, []) if name in frame.columns]


def mark_unresolved_number_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    frame.attrs[_UNRESOLVED_ATTR] = [name for name in columns if name in frame.columns]


def review_undeclared_numbers(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Record every observed undecided comma-formatted value, even in a mostly numeric column."""
    findings: list[dict[str, object]] = []
    for name, source in frame.select_dtypes(include=["string", "object", "category"]).items():
        unresolved = unresolved_comma_numbers(source)
        if not unresolved.any():
            continue
        findings.append({
            "column": str(name),
            "status": "preserved_text",
            "unresolved_count": int(unresolved.sum()),
            "reason": "A comma could be a decimal or grouping separator. The column was preserved as text.",
            "samples": [{"original": str(value)[:80], "parsed": None} for value in source[unresolved].head(3)],
        })
    _mark_findings(frame, findings)
    return findings


def _mark_findings(frame: pd.DataFrame, findings: list[dict[str, object]]) -> None:
    mark_unresolved_number_columns(frame, [
        str(finding["column"]) for finding in findings if finding["status"] == "preserved_text"
    ])


def _number_pattern(decimal: str, grouping: str | None) -> str:
    digits = r"[0-9]+"
    integer = digits
    if grouping:
        integer = rf"(?:{digits}|[0-9]{{1,3}}(?:{re.escape(grouping)}[0-9]{{3}})+)"
    point = re.escape(decimal)
    return rf"[+-]?(?:{integer}(?:{point}[0-9]*)?|{point}{digits})(?:[eE][+-]?{digits})?"


def read_delimited_numbers(
    raw: bytes,
    *,
    suffix: str,
    convention: NumberConvention,
    delimiter: Delimiter,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Apply an explicit convention to punctuated numerals and retain unresolved columns as text."""
    sep = _DELIMITERS.get(delimiter, "\t" if suffix == ".tsv" else ",")
    decimal, grouping = _CONVENTIONS[convention]
    try:
        original = pd.read_csv(io.BytesIO(raw), sep=sep, dtype="string")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError) as exc:
        raise DataIngestionError(
            "The delimited file could not be read.",
            suggestions=["Check the field delimiter, CSV quoting, and UTF-8 encoding."],
        ) from exc
    if not isinstance(original.index, pd.RangeIndex):
        raise DataIngestionError(
            "Delimited rows have more fields than the header.",
            suggestions=["Select the file's field delimiter and quote values that contain it."],
        )
    frame = original.copy()
    findings: list[dict[str, object]] = []
    pattern = _number_pattern(decimal, grouping)
    for name, source in original.items():
        tokens = source.str.strip()
        observed = tokens.notna()
        if not observed.any():
            continue
        punctuated = tokens.str.fullmatch(_PUNCTUATED_NUMBER, na=False)
        if not punctuated.any():
            # Leave labels, including digit identifiers with leading zeros, to the
            # existing text representation unless they are plain unpadded numbers.
            plain = tokens.str.fullmatch(r"[+-]?(?:0|[1-9][0-9]*)(?:[eE][+-]?[0-9]+)?", na=False)
            if bool(plain[observed].all()):
                numeric = pd.to_numeric(tokens, errors="coerce")
                if bool(np.isfinite(numeric[observed].to_numpy(dtype=float)).all()):
                    frame[name] = numeric
            continue

        valid = tokens.str.fullmatch(pattern, na=False)
        normalized = tokens.where(valid)
        if grouping:
            normalized = normalized.str.replace(grouping, "", regex=False)
        if decimal != ".":
            normalized = normalized.str.replace(decimal, ".", regex=False)
        numeric = pd.to_numeric(normalized, errors="coerce")
        invalid = observed & ~np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
        preserved = bool(invalid.any())
        if not preserved:
            frame[name] = numeric
        samples = []
        for position in np.flatnonzero((invalid if preserved else punctuated).to_numpy(dtype=bool))[:3]:
            samples.append({
                "original": str(source.iloc[position])[:80],
                "parsed": None if preserved else numeric.iloc[position],
            })
        findings.append({
            "column": str(name),
            "status": "preserved_text" if preserved else "parsed",
            "unresolved_count": int(invalid.sum()),
            "reason": (
                "At least one value violates the selected number format or is outside the finite numeric range. "
                "The entire column was preserved as text."
                if preserved
                else None
            ),
            "samples": samples,
        })
    _mark_findings(frame, findings)
    return frame, findings
