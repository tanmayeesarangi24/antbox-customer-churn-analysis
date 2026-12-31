# Dataset source

The project uses the official **Online Retail II** dataset from the UCI Machine Learning Repository. The dataset page lists the downloadable workbook as `online_retail_II.xlsx`; UCI distributes it in the official ZIP archive linked from that page.

- Dataset page: https://archive.ics.uci.edu/dataset/502/online+retail+ii
- Official UCI archive: https://archive.ics.uci.edu/static/public/502/online%2Bretail%2Bii.zip
- Expected local file: `data/raw/online_retail_II.xlsx`

## Download

From the repository root, run:

```powershell
python src/data_download.py
```

The script downloads the official archive to a temporary location, extracts only the original Excel workbook into `data/raw/`, checks the XLSX container for integrity, and leaves the workbook contents unchanged. It skips downloading when a valid workbook already exists. If a download or validation fails, it reports the error and exits with a nonzero status.

The workbook is the raw source artifact. Keep it unchanged; later workflow steps should read it and write any processed data to `data/processed/`.
