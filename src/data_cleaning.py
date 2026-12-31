"""Load, inspect, standardise, and clean the UCI Online Retail II workbook."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKBOOK = PROJECT_ROOT / "data" / "raw" / "online_retail_II.xlsx"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "cleaned_transactions.csv"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "data_quality_report.md"

ALIASES = {
    "invoice": "invoice_no", "invoiceno": "invoice_no", "invoice_number": "invoice_no",
    "stockcode": "stock_code", "description": "description", "quantity": "quantity",
    "invoicedate": "invoice_date", "price": "unit_price", "unitprice": "unit_price",
    "customerid": "customer_id", "country": "country",
}
REQUIRED_COLUMNS = {"invoice_no", "quantity", "invoice_date", "unit_price", "customer_id"}


def _canonical_name(name: Any) -> str:
    value = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    compact = value.replace("_", "")
    return ALIASES.get(value, ALIASES.get(compact, value))


def standardise_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with canonical column names and consistent core types."""
    result = frame.copy()
    result.columns = [_canonical_name(column) for column in result.columns]
    if result.columns.duplicated().any():
        raise ValueError("Column standardisation produced duplicate column names.")
    missing = REQUIRED_COLUMNS.difference(result.columns)
    if missing:
        raise ValueError(f"Workbook is missing required columns: {', '.join(sorted(missing))}")

    for column in ("invoice_no", "stock_code", "description", "country"):
        if column in result:
            result[column] = result[column].astype("string").str.strip()
    result["invoice_no"] = result["invoice_no"].str.upper()
    result["quantity"] = pd.to_numeric(result["quantity"], errors="coerce")
    result["unit_price"] = pd.to_numeric(result["unit_price"], errors="coerce")
    result["invoice_date"] = pd.to_datetime(result["invoice_date"], errors="coerce")

    customer_numeric = pd.to_numeric(result["customer_id"], errors="coerce")
    customer_numeric = customer_numeric.where(
        customer_numeric.isna() | (customer_numeric % 1 == 0)
    )
    result["customer_id"] = customer_numeric.astype("Int64")
    return result


def clean_transactions(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean rows using an exclusive exclusion order and calculate line revenue.

    Exclusion priority: exact duplicate, cancellation invoice, return quantity,
    invalid/zero quantity, invalid/zero price, missing customer, invalid invoice,
    invalid invoice date. Each input row is counted in at most one category.
    """
    data = standardise_transactions(frame)
    input_rows = len(data)
    raw_duplicates = int(data.duplicated(keep="first").sum())
    data = data.drop_duplicates(keep="first").copy()
    exclusions: dict[str, int] = {"exact_duplicates": raw_duplicates}

    def exclude(mask: pd.Series, label: str) -> None:
        nonlocal data
        mask = mask.reindex(data.index, fill_value=False).fillna(False)
        exclusions[label] = int(mask.sum())
        data = data.loc[~mask].copy()

    exclude(data["invoice_no"].str.startswith("C", na=False), "cancelled_invoices")
    exclude(data["quantity"].lt(0), "returns_negative_quantity")
    exclude(data["quantity"].isna() | data["quantity"].eq(0), "invalid_or_zero_quantity")
    exclude(data["unit_price"].isna() | data["unit_price"].le(0), "invalid_or_zero_price")
    exclude(data["customer_id"].isna(), "missing_customer_id")
    exclude(data["invoice_no"].isna() | data["invoice_no"].eq(""), "missing_invoice_number")
    exclude(data["invoice_date"].isna(), "invalid_invoice_date")

    data["line_revenue"] = data["quantity"] * data["unit_price"]
    data = data.sort_values(["invoice_date", "invoice_no"], kind="stable").reset_index(drop=True)
    exclusions["retained_purchase_rows"] = len(data)
    if sum(exclusions.values()) != input_rows:
        raise AssertionError("Exclusive cleaning counts do not reconcile to input rows.")
    return data, {"input_rows": input_rows, "exclusions": exclusions}


def _counts(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts(dropna=False).items()}


def load_and_inspect_workbook(path: Path = DEFAULT_WORKBOOK) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load all workbook sheets, combine them, and calculate source diagnostics."""
    if not path.is_file():
        raise FileNotFoundError(f"Workbook not found: {path}")
    sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
    if not sheets:
        raise ValueError(f"Workbook contains no worksheets: {path}")
    sheet_rows = {str(name): int(len(sheet)) for name, sheet in sheets.items()}
    combined = pd.concat(sheets.values(), ignore_index=True, sort=False)
    standard = standardise_transactions(combined)
    cleaned, clean_audit = clean_transactions(combined)

    numeric_quantity = pd.to_numeric(combined[combined.columns[[
        _canonical_name(column) for column in combined.columns
    ].index("quantity")]], errors="coerce")
    numeric_price = pd.to_numeric(combined[combined.columns[[
        _canonical_name(column) for column in combined.columns
    ].index("unit_price")]], errors="coerce")
    invoice_col = "invoice_no"
    customer_col = "customer_id"
    quantity_col = "quantity"
    date_values = standard["invoice_date"].dropna()
    cancellation_mask = standard[invoice_col].str.startswith("C", na=False)
    returns_mask = standard[quantity_col].lt(0) & ~cancellation_mask
    country_col = "country" if "country" in standard else None
    country_counts = _counts(standard[country_col]) if country_col else {}
    audit: dict[str, Any] = {
        "workbook": path.name,
        "sheets": sheet_rows,
        "raw_rows": int(len(combined)),
        "raw_columns": [str(column) for column in combined.columns],
        "standardised_columns": list(standard.columns),
        "raw_dtypes": {str(k): str(v) for k, v in combined.dtypes.items()},
        "missing_values": {str(k): int(v) for k, v in combined.isna().sum().items()},
        "date_start": date_values.min() if not date_values.empty else None,
        "date_end": date_values.max() if not date_values.empty else None,
        "exact_duplicate_rows": int(standard.duplicated(keep="first").sum()),
        "cancelled_invoice_rows": int(cancellation_mask.sum()),
        "return_rows_negative_quantity": int(returns_mask.sum()),
        "invalid_or_zero_quantity_rows": int((numeric_quantity.isna() | numeric_quantity.eq(0)).sum()),
        "negative_quantity_rows": int(numeric_quantity.lt(0).sum()),
        "invalid_or_zero_price_rows": int((numeric_price.isna() | numeric_price.le(0)).sum()),
        "missing_customer_id_rows": int(standard[customer_col].isna().sum()),
        "country_counts": country_counts,
        "cleaning": clean_audit,
        "cleaned_rows": int(len(cleaned)),
        "cleaned_customers": int(cleaned["customer_id"].nunique()),
        "cleaned_date_start": cleaned["invoice_date"].min() if len(cleaned) else None,
        "cleaned_date_end": cleaned["invoice_date"].max() if len(cleaned) else None,
    }
    return cleaned, audit


def write_data_quality_report(audit: dict[str, Any], path: Path = DEFAULT_REPORT) -> None:
    """Write a Markdown report from calculated workbook diagnostics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    start = audit["date_start"].date().isoformat() if audit["date_start"] is not None else "Not available"
    end = audit["date_end"].date().isoformat() if audit["date_end"] is not None else "Not available"
    clean_start = audit["cleaned_date_start"].date().isoformat() if audit["cleaned_date_start"] is not None else "Not available"
    clean_end = audit["cleaned_date_end"].date().isoformat() if audit["cleaned_date_end"] is not None else "Not available"
    exclusion_lines = "\n".join(
        f"| {label.replace('_', ' ')} | {count:,} |"
        for label, count in audit["cleaning"]["exclusions"].items()
    )
    missing_lines = "\n".join(
        f"| `{column}` | {count:,} |" for column, count in audit["missing_values"].items()
    )
    dtype_lines = "\n".join(
        f"| `{column}` | `{dtype}` |" for column, dtype in audit["raw_dtypes"].items()
    )
    countries = sorted(audit["country_counts"].items(), key=lambda item: (-item[1], item[0]))[:15]
    country_lines = "\n".join(f"| {country} | {count:,} |" for country, count in countries) or "| No country column | 0 |"
    sheet_lines = "\n".join(f"| {name} | {rows:,} |" for name, rows in audit["sheets"].items())
    column_lines = ", ".join(f"`{column}`" for column in audit["standardised_columns"])
    body = f'''# Data Quality Report

Generated from `{audit["workbook"]}` by `src/run_pipeline.py`. Counts below are calculated from the workbook during this run.

## Workbook and inspection

- Worksheets: {len(audit["sheets"])}
- Source dimensions: {audit["raw_rows"]:,} rows x {len(audit["raw_columns"]):,} columns
- Standardised columns: {column_lines}
- Parsed source date coverage: {start} to {end}

| Worksheet | Rows |
|---|---:|
{sheet_lines}

Source data types reported by pandas:

| Source column | Data type |
|---|---|
{dtype_lines}

## Source quality findings

| Column | Missing values |
|---|---:|
{missing_lines}

- Exact duplicate rows: {audit["exact_duplicate_rows"]:,}
- Rows with invoice numbers beginning with C: {audit["cancelled_invoice_rows"]:,}
- Negative-quantity return rows outside C invoices: {audit["return_rows_negative_quantity"]:,}
- Invalid or zero quantity rows (diagnostic count): {audit["invalid_or_zero_quantity_rows"]:,}
- Negative quantity rows (diagnostic count): {audit["negative_quantity_rows"]:,}
- Invalid or zero unit price rows (diagnostic count): {audit["invalid_or_zero_price_rows"]:,}
- Missing customer IDs: {audit["missing_customer_id_rows"]:,}

Country distribution, top 15 source values (including missing values when present):

| Country | Rows |
|---|---:|
{country_lines}

## Cleaning policy

Column names are standardised to lowercase snake case and mapped to canonical transaction fields. Invoice identifiers and descriptive text are strings; invoice dates are parsed as datetimes; quantity and unit price are numeric; customer IDs are nullable integers. Rows are excluded in this priority order so each source row contributes to at most one exclusion count: exact duplicate; C-prefixed cancellation; negative-quantity return; missing, unparsable, or zero quantity; missing, unparsable, zero, or negative unit price; missing customer ID; missing invoice number; invalid invoice date. The first copy of an exact duplicate is retained.

All retained quantities and prices are positive. No country or high-value transaction filter is applied, so valid international and wholesale purchases remain. `line_revenue` is quantity multiplied by unit price. Since cancellation and return rows are excluded, customer `total_net_spend` in this stage is the sum of retained positive purchase line revenue; it is a descriptive all-history summary, not a temporal modeling feature.

| Mutually exclusive outcome | Rows |
|---|---:|
{exclusion_lines}

## Cleaned output

- Retained purchase rows: {audit["cleaned_rows"]:,}
- Customers represented: {audit["cleaned_customers"]:,}
- Retained date coverage: {clean_start} to {clean_end}
- Output: `data/processed/cleaned_transactions.csv`
- Customer summary: `data/processed/customer_features.csv`

The original workbook is read-only input and is not modified.
'''
    path.write_text(body, encoding="utf-8")


def run_cleaning(workbook: Path = DEFAULT_WORKBOOK) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create the cleaned transaction CSV and data-quality report."""
    cleaned, audit = load_and_inspect_workbook(workbook)
    DEFAULT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(DEFAULT_OUTPUT, index=False, date_format="%Y-%m-%d %H:%M:%S")
    write_data_quality_report(audit)
    print(f"Cleaned {audit['raw_rows']:,} source rows to {len(cleaned):,} purchase rows.")
    print(f"Saved cleaned transactions: {DEFAULT_OUTPUT}")
    print(f"Saved data quality report: {DEFAULT_REPORT}")
    return cleaned, audit
