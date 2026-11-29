from __future__ import annotations

import csv
import io
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app

_LOCALE_CSV = b"Price;Units;Tracking ID\n1,23;1;001\n2,34;2;002\n3,45;3;003\n"


@pytest.mark.integration
def test_number_format_preview_applies_to_eda_cleaning_and_csv_export() -> None:
    headers = {"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}
    with TestClient(create_app(), headers=headers) as client:
        path = "/api/workbench/s01/upload"
        files = {"file": ("prices.csv", _LOCALE_CSV, "text/csv")}
        settings = {"delimiter": "semicolon", "number_convention": "comma_decimal"}
        preview = client.post(path, files=files, data={**settings, "preview_only": "true"})
        assert preview.status_code == 200, preview.text
        finding = preview.json()["number_parsing"][0]
        assert finding["column"] == "Price"
        assert finding["samples"][0] == {"original": "1,23", "parsed": 1.23}
        assert client.post("/api/workbench/s04/eda").status_code != 200

        rest_preview = client.post("/api/v1/data/upload", files=files, data={**settings, "preview_only": "true"})
        assert rest_preview.json() == preview.json()
        intake = client.post(path, files=files, data=settings)
        assert intake.status_code == 200, intake.text
        assert {"Price", "Units"} <= set(intake.json()["state"]["numeric_columns"])
        assert "Tracking ID" not in intake.json()["state"]["numeric_columns"]

        clean = client.post("/api/workbench/s01/clean", json={"drop_duplicates": False})
        assert clean.status_code == 200, clean.text
        eda = client.post("/api/workbench/s04/eda")
        assert eda.status_code == 200, eda.text
        result = eda.json()
        price = next(item for item in result["distributions"] if item["column"].casefold() == "price")
        assert (price["mean"], price["min"], price["max"]) == pytest.approx((2.34, 1.23, 3.45))
        assert sum(entry["count"] for entry in price["bins"]) == 3

        exported = client.get("/api/workbench/s01/export-clean/csv")
        assert exported.status_code == 200, exported.text
        rows = [{key.casefold().replace(" ", "_"): value for key, value in row.items()}
                for row in csv.DictReader(io.StringIO(exported.text))]
        assert [row["price"] for row in rows] == ["1.23", "2.34", "3.45"]
        assert [row["tracking_id"] for row in rows] == ["001", "002", "003"]


@pytest.mark.integration
def test_undeclared_or_inconsistent_numbers_remain_text() -> None:
    headers = {"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}
    with TestClient(create_app(), headers=headers) as client:
        path = "/api/workbench/s01/upload"
        files = {"file": ("prices.csv", b'Price,Units\n"1,23",1\n2.34,2\n3.45,3\n', "text/csv")}
        for data in ({}, {"number_convention": "dot_decimal_comma_group"}):
            intake = client.post(path, files=files, data=data)
            assert intake.status_code == 200, intake.text
            review = intake.json()["intake_audit"]["number_format_review"][0]
            assert review["column"] == "Price"
            assert review["unresolved_count"] == 1
            assert review["reason"]
            cleaned = client.post("/api/workbench/s01/clean", json={"drop_duplicates": False})
            assert cleaned.status_code == 200, cleaned.text
            analysis = client.post("/api/workbench/s04/eda")
            assert analysis.status_code == 200, analysis.text
            assert all(row["column"].casefold() != "price" for row in analysis.json()["distributions"])
            assert "1,23" in client.get("/api/workbench/s01/export-clean/csv").text
