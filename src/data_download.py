"""Download the original UCI Online Retail II workbook to data/raw/."""

from __future__ import annotations

import os
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import BinaryIO

DATASET_PAGE = "https://archive.ics.uci.edu/dataset/502/online+retail+ii"
DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/502/online%2Bretail%2Bii.zip"
WORKBOOK_NAME = "online_retail_II.xlsx"
CHUNK_SIZE = 1024 * 1024

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
WORKBOOK_PATH = RAW_DIR / WORKBOOK_NAME


def _is_valid_workbook(path: Path) -> bool:
    """Return whether path is a readable XLSX ZIP with the expected workbook parts."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path) as workbook:
            names = set(workbook.namelist())
            required_parts = {"[Content_Types].xml", "xl/workbook.xml"}
            return required_parts.issubset(names) and workbook.testzip() is None
    except (OSError, zipfile.BadZipFile, RuntimeError):
        return False


def _copy_response(response: BinaryIO, destination: Path, content_length: int | None) -> None:
    downloaded = 0
    with destination.open("wb") as output:
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            output.write(chunk)
            downloaded += len(chunk)
            if content_length:
                percent = min(downloaded * 100 // content_length, 100)
                print(f"Downloading UCI archive: {percent}% ({downloaded:,}/{content_length:,} bytes)")
            else:
                print(f"Downloaded {downloaded:,} bytes...")
    if downloaded == 0:
        raise ValueError("The UCI server returned an empty download.")


def download_dataset() -> Path:
    """Download and extract the original workbook, leaving it otherwise unchanged."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if _is_valid_workbook(WORKBOOK_PATH):
        print(f"Valid workbook already exists; skipping download: {WORKBOOK_PATH}")
        return WORKBOOK_PATH
    if WORKBOOK_PATH.exists():
        print(f"Existing file is not a valid XLSX workbook; replacing it after validation: {WORKBOOK_PATH}")

    print(f"Downloading Online Retail II from UCI: {DATASET_PAGE}")
    archive_path: Path | None = None
    workbook_temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="uci_online_retail_ii_", suffix=".zip", delete=False) as tmp:
            archive_path = Path(tmp.name)
        request = urllib.request.Request(
            DOWNLOAD_URL,
            headers={"User-Agent": "AntBox-Customer-Churn-Analysis/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            raw_length = response.headers.get("Content-Length")
            content_length = int(raw_length) if raw_length and raw_length.isdigit() else None
            _copy_response(response, archive_path, content_length)

        if not zipfile.is_zipfile(archive_path):
            raise ValueError("The response from UCI is not a valid ZIP archive.")
        with zipfile.ZipFile(archive_path) as archive:
            try:
                workbook_info = next(
                    info for info in archive.infolist()
                    if Path(info.filename).name.lower() == WORKBOOK_NAME.lower()
                )
            except StopIteration as exc:
                raise ValueError(f"UCI archive does not contain {WORKBOOK_NAME}.") from exc
            if workbook_info.is_dir():
                raise ValueError(f"UCI archive entry {WORKBOOK_NAME} is a directory, not a workbook.")
            with tempfile.NamedTemporaryFile(
                prefix="online_retail_II_", suffix=".xlsx", dir=RAW_DIR, delete=False
            ) as tmp:
                workbook_temp = Path(tmp.name)
            with archive.open(workbook_info) as source, workbook_temp.open("wb") as output:
                while True:
                    chunk = source.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    output.write(chunk)

        if not _is_valid_workbook(workbook_temp):
            raise ValueError("The extracted workbook failed XLSX integrity validation.")
        os.replace(workbook_temp, WORKBOOK_PATH)
        workbook_temp = None
        print(f"Verified original workbook saved to: {WORKBOOK_PATH}")
        return WORKBOOK_PATH
    except (urllib.error.URLError, TimeoutError, OSError, zipfile.BadZipFile, ValueError) as exc:
        print(f"Dataset download failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    finally:
        for temporary_path in (archive_path, workbook_temp):
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass


if __name__ == "__main__":
    download_dataset()
