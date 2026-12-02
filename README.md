# Wine Quality ETL Pipeline

A containerized ETL (extract, transform, load) pipeline that combines the UCI red and
white wine datasets, cleans them, and saves the **average alcohol content and number of
wines for each wine type and quality score**.

## Architecture

![Architecture diagram](assets/architecture.svg)

| Stage | Function(s) in `src/etl.py` | What it does |
|---|---|---|
| Extract | `extract()` | Reads each semicolon-separated CSV and adds a `wine_type` column (`red` / `white`). |
| Transform | `transform()` → `standardize_columns()`, `validate()`, `remove_duplicates()`, `summarize()` | Combines both tables, renames columns to snake_case, rejects rows with missing/non-numeric values, alcohol ≤ 0, or quality outside 0–10, removes exact duplicate rows, then groups by `wine_type` and `quality`. |
| Load | `load()` | Writes the summary to `output/wine_summary.csv`. |
| Run | `run_pipeline()`, `main()` | Runs the three stages in order and prints run metrics. |

## Data source

[Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality), UCI Machine Learning
Repository (licensed CC BY 4.0). Files: `data/winequality-red.csv` (1,599 rows) and
`data/winequality-white.csv` (4,898 rows).

> P. Cortez, A. Cerdeira, F. Almeida, T. Matos, and J. Reis. *Modeling wine preferences by
> data mining from physicochemical properties.* Decision Support Systems, 47(4):547–553, 2009.
> https://doi.org/10.24432/C56S3T

## Requirements

Only [Docker](https://docs.docker.com/get-docker/). Python and the libraries in
`requirements.txt` (pandas, pytest) are installed inside the image. No environment variables
or accounts are needed.

## Build

```bash
docker build -t wine-etl .
```

## Run the pipeline

Mount the host `output/` folder so the result is still there after the container exits.

PowerShell (Windows):

```powershell
docker run --rm -v "${PWD}/output:/app/output" wine-etl
```

macOS / Linux / Git Bash:

```bash
docker run --rm -v "$(pwd)/output:/app/output" wine-etl
```

The sample data is copied into the image, so no input mount is needed. To run on different
files with the same names, also mount a data folder: `-v "${PWD}/data:/app/data"`.

## Run the tests

```bash
docker run --rm wine-etl pytest -v
```

7 tests in `tests/test_etl.py` run against small, hand-written samples in `tests/data/`
(including a duplicate row, a blank alcohol value, and a non-numeric quality score). pytest
exits with a non-zero status if any test fails.

| Required case | Test |
|---|---|
| Extraction | `test_extract_reads_all_rows_and_adds_wine_type` |
| Transformation | `test_standardize_columns_makes_snake_case`, `test_transform_averages_alcohol_and_counts_duplicate_once` |
| Invalid or missing data | `test_invalid_rows_are_rejected`, `test_validate_rejects_out_of_range_values` |
| Loading | `test_load_writes_expected_columns_and_values` |
| Complete pipeline | `test_full_pipeline_on_sample_produces_expected_summary` |

## Run the published image (no build needed)

The image is published to the GitHub Container Registry with a version tag
([package page](https://github.com/Owenwalton44/Data-Project-1/pkgs/container/wine-etl)).

PowerShell (Windows):

```powershell
docker run --rm -v "${PWD}/output:/app/output" ghcr.io/owenwalton44/wine-etl:1.0.0
```

macOS / Linux / Git Bash:

```bash
docker run --rm -v "$(pwd)/output:/app/output" ghcr.io/owenwalton44/wine-etl:1.0.0
```

Tests run from the published image too: `docker run --rm ghcr.io/owenwalton44/wine-etl:1.0.0 pytest -v`

The image is built for `linux/amd64`.

How it was published:

```bash
docker build --provenance=false --sbom=false -t wine-etl .
docker tag wine-etl ghcr.io/owenwalton44/wine-etl:1.0.0
docker login ghcr.io -u owenwalton44          # password = GitHub token with write:packages
docker push ghcr.io/owenwalton44/wine-etl:1.0.0
```

## Cloud run (AWS EC2)

The published image was run on an AWS EC2 instance (Amazon Linux 2023, t3.micro):

```bash
sudo dnf install -y docker && sudo systemctl start docker && sudo usermod -aG docker ec2-user
# log out and back in, then:
mkdir output
docker run --rm -v "$(pwd)/output:/app/output" ghcr.io/owenwalton44/wine-etl:1.0.0
hostname && ls -l output && cat output/wine_summary.csv
```

Evidence of the run and the saved output on the instance:

![EC2 run](assets/ec2-run.png)

## Output

**Location:** `output/wine_summary.csv` on the host (`/app/output/wine_summary.csv` inside the
container). A copy of the expected result is committed at
[`expected_output/wine_summary.csv`](expected_output/wine_summary.csv).

| wine_type | quality | avg_alcohol | wine_count |
|---|---|---|---|
| red | 3 | 9.96 | 10 |
| red | 4 | 10.27 | 53 |
| red | 5 | 9.89 | 577 |
| red | 6 | 10.66 | 535 |
| red | 7 | 11.49 | 167 |
| red | 8 | 12.16 | 17 |
| white | 3 | 10.34 | 20 |
| white | 4 | 10.20 | 153 |
| white | 5 | 9.86 | 1175 |
| white | 6 | 10.65 | 1788 |
| white | 7 | 11.52 | 689 |
| white | 8 | 11.88 | 131 |
| white | 9 | 12.18 | 5 |

Each run also prints metrics:

```
Run metrics
  rows_read: 6497
  rows_rejected: 0
  duplicates_removed: 1177
  rows_kept: 5320
  rows_written: 13
  output_file: output/wine_summary.csv
  elapsed_seconds: 0.022
```

## Project layout

```
├── Dockerfile
├── requirements.txt
├── pytest.ini
├── src/etl.py                 # pipeline code
├── data/                      # sample input (UCI wine CSVs)
├── tests/
│   ├── test_etl.py            # automated tests
│   └── data/                  # small fixed test inputs
├── output/                    # pipeline writes here (mounted from host)
├── expected_output/           # example of the expected result
└── assets/architecture.svg    # architecture diagram
```

## Credits and license

- Data: UCI Machine Learning Repository, Wine Quality dataset (Cortez et al., 2009), CC BY 4.0.
- Libraries: [pandas](https://pandas.pydata.org/), [pytest](https://pytest.org/).
- Code: licensed under the MIT License (see [LICENSE](LICENSE)).
