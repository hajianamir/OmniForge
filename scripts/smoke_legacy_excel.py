"""Verify legacy Excel ingestion with only the provisioned runtime dependencies."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from omniforge.data.ingestion import DataIngestionEngine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Path to the synthetic BIFF8 smoke fixture")
    path = parser.parse_args().workbook
    with path.open("rb") as stream:
        if stream.read(8) != bytes.fromhex("d0cf11e0a1b11ae1"):
            raise SystemExit("Expected an OLE workbook, not an OOXML or renamed text fixture")

    engine = DataIngestionEngine(optimize_dtypes=False)
    sheets = engine.list_excel_sheets(path)
    if sheets != ["North", "South"]:
        raise SystemExit(f"Unexpected worksheet list: {sheets!r}")

    frame = engine.ingest(path, sheet_name="South").data
    expected = [{"Asset": "S-02", "Reading": 12.5, "Observed on": datetime(2025, 2, 3)}]
    if frame.to_dict(orient="records") != expected:
        raise SystemExit("Legacy Excel read did not return the selected sheet's expected values")
    print("Verified legacy BIFF8 sheet discovery and selected-sheet text, numeric and date values")


if __name__ == "__main__":
    main()
