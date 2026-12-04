"""Tests for data loader module across CSV, XLSX, and ODS formats."""

from pathlib import Path
import pytest
import pandas as pd
from src.data_loader import (
    compute_file_hash,
    detect_file_format,
    get_workbook_sheets,
    inspect_file,
    load_raw_data,
)


@pytest.fixture
def sample_data_dir():
    return Path(__file__).resolve().parent.parent / "sample_data"


def test_format_detection():
    assert detect_file_format("returns.csv") == "CSV"
    assert detect_file_format("data.XLSX") == "XLSX"
    assert detect_file_format("sheet.ods") == "ODS"
    with pytest.raises(ValueError):
        detect_file_format("unknown.txt")


def test_load_csv(sample_data_dir):
    csv_file = sample_data_dir / "synthetic_funds.csv"
    assert csv_file.exists()

    info = inspect_file(csv_file, csv_file.name)
    assert info["format"] == "CSV"
    assert len(info["file_hash"]) == 64
    assert info["sheets"] == []

    df = load_raw_data(csv_file, "CSV")
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 24
    assert "Month" in df.columns
    assert "Equity Growth Fund" in df.columns


def test_load_xlsx_with_sheets(sample_data_dir):
    xlsx_file = sample_data_dir / "synthetic_funds.xlsx"
    assert xlsx_file.exists()

    info = inspect_file(xlsx_file, xlsx_file.name)
    assert info["format"] == "XLSX"
    assert "SCF.2" in info["sheets"]
    assert "Overview" in info["sheets"]
    assert info["default_sheet"] == "SCF.2"

    # Load default sheet SCF.2
    df = load_raw_data(xlsx_file, "XLSX", sheet_name="SCF.2")
    assert len(df) == 24
    assert "Month" in df.columns

    # Load alternative sheet
    df_meta = load_raw_data(xlsx_file, "XLSX", sheet_name="Overview")
    assert "Notes" in df_meta.columns


def test_load_ods_with_sheets(sample_data_dir):
    ods_file = sample_data_dir / "synthetic_funds.ods"
    assert ods_file.exists()

    info = inspect_file(ods_file, ods_file.name)
    assert info["format"] == "ODS"
    assert "SCF.2" in info["sheets"]
    assert info["default_sheet"] == "SCF.2"

    df = load_raw_data(ods_file, "ODS", sheet_name="SCF.2")
    assert len(df) == 24
    assert "Month" in df.columns
    assert "Equity Growth Fund" in df.columns


def test_file_hash_consistency(sample_data_dir):
    csv_file = sample_data_dir / "synthetic_funds.csv"
    hash1 = compute_file_hash(csv_file)
    with open(csv_file, "rb") as f:
        content = f.read()
    hash2 = compute_file_hash(content)
    assert hash1 == hash2
