# Data Quality Report

Generated from `online_retail_II.xlsx` by `src/run_pipeline.py`. Counts below are calculated from the workbook during this run.

## Workbook and inspection

- Worksheets: 2
- Source dimensions: 1,067,371 rows x 8 columns
- Standardised columns: `invoice_no`, `stock_code`, `description`, `quantity`, `invoice_date`, `unit_price`, `customer_id`, `country`
- Parsed source date coverage: 2009-12-01 to 2011-12-09

| Worksheet | Rows |
|---|---:|
| Year 2009-2010 | 525,461 |
| Year 2010-2011 | 541,910 |

Source data types reported by pandas:

| Source column | Data type |
|---|---|
| `Invoice` | `object` |
| `StockCode` | `object` |
| `Description` | `object` |
| `Quantity` | `int64` |
| `InvoiceDate` | `datetime64[us]` |
| `Price` | `float64` |
| `Customer ID` | `float64` |
| `Country` | `str` |

## Source quality findings

| Column | Missing values |
|---|---:|
| `Invoice` | 0 |
| `StockCode` | 0 |
| `Description` | 4,382 |
| `Quantity` | 0 |
| `InvoiceDate` | 0 |
| `Price` | 0 |
| `Customer ID` | 243,007 |
| `Country` | 0 |

- Exact duplicate rows: 34,335
- Rows with invoice numbers beginning with C: 19,494
- Negative-quantity return rows outside C invoices: 3,457
- Invalid or zero quantity rows (diagnostic count): 0
- Negative quantity rows (diagnostic count): 22,950
- Invalid or zero unit price rows (diagnostic count): 6,207
- Missing customer IDs: 243,007

Country distribution, top 15 source values (including missing values when present):

| Country | Rows |
|---|---:|
| United Kingdom | 981,330 |
| EIRE | 17,866 |
| Germany | 17,624 |
| France | 14,330 |
| Netherlands | 5,140 |
| Spain | 3,811 |
| Switzerland | 3,189 |
| Belgium | 3,123 |
| Portugal | 2,620 |
| Australia | 1,913 |
| Channel Islands | 1,664 |
| Italy | 1,534 |
| Norway | 1,455 |
| Sweden | 1,364 |
| Cyprus | 1,176 |

## Cleaning policy

Column names are standardised to lowercase snake case and mapped to canonical transaction fields. Invoice identifiers and descriptive text are strings; invoice dates are parsed as datetimes; quantity and unit price are numeric; customer IDs are nullable integers. Rows are excluded in this priority order so each source row contributes to at most one exclusion count: exact duplicate; C-prefixed cancellation; negative-quantity return; missing, unparsable, or zero quantity; missing, unparsable, zero, or negative unit price; missing customer ID; missing invoice number; invalid invoice date. The first copy of an exact duplicate is retained.

All retained quantities and prices are positive. No country or high-value transaction filter is applied, so valid international and wholesale purchases remain. `line_revenue` is quantity multiplied by unit price. Since cancellation and return rows are excluded, customer `total_net_spend` in this stage is the sum of retained positive purchase line revenue; it is a descriptive all-history summary, not a temporal modeling feature.

| Mutually exclusive outcome | Rows |
|---|---:|
| exact duplicates | 34,335 |
| cancelled invoices | 19,104 |
| returns negative quantity | 3,393 |
| invalid or zero quantity | 0 |
| invalid or zero price | 2,626 |
| missing customer id | 228,488 |
| missing invoice number | 0 |
| invalid invoice date | 0 |
| retained purchase rows | 779,425 |

## Cleaned output

- Retained purchase rows: 779,425
- Customers represented: 5,878
- Retained date coverage: 2009-12-01 to 2011-12-09
- Output: `data/processed/cleaned_transactions.csv`
- Customer summary: `data/processed/customer_features.csv`

The original workbook is read-only input and is not modified.
