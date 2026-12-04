"""Data loader module for CSV, Excel (.xlsx), and OpenDocument (.ods) files."""

import hashlib
import io
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple, Union
import openpyxl
import pandas as pd


def compute_file_hash(file_source: Union[str, Path, bytes, BinaryIO]) -> str:
    """Compute SHA-256 hash of file content for deduplication and audit tracking."""
    sha256 = hashlib.sha256()
    if isinstance(file_source, (str, Path)):
        with open(file_source, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
    elif isinstance(file_source, bytes):
        sha256.update(file_source)
    else:
        # BinaryIO / BytesIO
        current_pos = file_source.tell() if hasattr(file_source, "tell") else None
        try:
            if hasattr(file_source, "seek"):
                file_source.seek(0)
            for chunk in iter(lambda: file_source.read(65536), b""):
                sha256.update(chunk)
        finally:
            if current_pos is not None and hasattr(file_source, "seek"):
                file_source.seek(current_pos)
    return sha256.hexdigest()


def detect_file_format(filename: str) -> str:
    """Detect file format from filename extension."""
    lower = filename.lower()
    if lower.endswith(".csv"):
        return "CSV"
    elif lower.endswith(".xlsx"):
        return "XLSX"
    elif lower.endswith(".ods"):
        return "ODS"
    else:
        raise ValueError(f"Unsupported file format: {filename}. Supported formats are CSV (.csv), Excel (.xlsx), and OpenDocument (.ods).")


def get_workbook_sheets(file_source: Union[str, Path, bytes, BinaryIO], file_format: str) -> List[str]:
    """Retrieve sheet names from an Excel or ODS workbook."""
    if file_format == "CSV":
        return []
    elif file_format == "XLSX":
        if isinstance(file_source, bytes):
            source = io.BytesIO(file_source)
        elif hasattr(file_source, "seek"):
            source = file_source
        else:
            source = str(file_source)
        wb = openpyxl.load_workbook(source, read_only=True)
        sheets = wb.sheetnames
        wb.close()
        return sheets
    elif file_format == "ODS":
        if isinstance(file_source, bytes):
            source = io.BytesIO(file_source)
        elif hasattr(file_source, "seek"):
            source = file_source
        else:
            source = str(file_source)
        # Use pandas ExcelFile with odf engine
        excel_file = pd.ExcelFile(source, engine="odf")
        sheets = excel_file.sheet_names
        return sheets
    else:
        raise ValueError(f"Unsupported format for sheet discovery: {file_format}")


def inspect_file(
    file_source: Union[str, Path, bytes, BinaryIO],
    filename: str
) -> Dict[str, Union[str, List[str], Optional[str]]]:
    """Inspect file metadata: format, SHA-256 hash, available sheets, and recommended default sheet."""
    file_hash = compute_file_hash(file_source)
    fmt = detect_file_format(filename)
    sheets = get_workbook_sheets(file_source, fmt) if fmt in ("XLSX", "ODS") else []
    
    default_sheet = None
    if fmt in ("XLSX", "ODS"):
        if "SCF.2" in sheets:
            default_sheet = "SCF.2"
        elif sheets:
            default_sheet = sheets[0]

    return {
        "filename": Path(filename).name,
        "format": fmt,
        "file_hash": file_hash,
        "sheets": sheets,
        "default_sheet": default_sheet,
    }


def load_raw_data(
    file_source: Union[str, Path, bytes, BinaryIO],
    file_format: str,
    sheet_name: Optional[str] = None
) -> pd.DataFrame:
    """
    Load raw dataframe from CSV, XLSX, or ODS.
    Preserves raw cell values without converting blanks to zero or coercing types.
    """
    if isinstance(file_source, bytes):
        source = io.BytesIO(file_source)
    elif hasattr(file_source, "seek"):
        file_source.seek(0)
        source = file_source
    else:
        source = str(file_source)

    if file_format == "CSV":
        # Keep empty strings as NA, do not coerce strings
        df = pd.read_csv(source, dtype=object)
    elif file_format == "XLSX":
        df = pd.read_excel(
            source,
            sheet_name=sheet_name or 0,
            engine="openpyxl",
            dtype=object
        )
    elif file_format == "ODS":
        df = pd.read_excel(
            source,
            sheet_name=sheet_name or 0,
            engine="odf",
            dtype=object
        )
    else:
        raise ValueError(f"Unsupported format: {file_format}")

    # Remove completely empty rows and columns
    df = df.dropna(how="all", axis=0).dropna(how="all", axis=1)
    return df
