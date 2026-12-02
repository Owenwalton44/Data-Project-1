"""Wine Quality ETL pipeline.

Extract the UCI red and white wine CSV files, transform them into a clean
combined table and a summary, and load the summary to a CSV file.
"""

import argparse
import time
from pathlib import Path

import pandas as pd

INPUT_FILES = {
    "red": "winequality-red.csv",
    "white": "winequality-white.csv",
}
OUTPUT_FILE = "wine_summary.csv"

def extract(path: str | Path, wine_type: str) -> pd.DataFrame:
    """Read one semicolon-separated wine CSV and tag every row with its type.

    Args:
        path: Location of the CSV file.
        wine_type: Label to store in the ``wine_type`` column ("red" or "white").

    Returns:
        A DataFrame with the original columns plus ``wine_type``.
    """
    df = pd.read_csv(path, sep=";")
    df["wine_type"] = wine_type
    return df


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, e.g. "fixed acidity" -> "fixed_acidity"."""
    out = df.copy()
    out.columns = [col.strip().lower().replace(" ", "_") for col in out.columns]
    return out


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into valid and rejected.

    Every measurement column is converted to a number; text such as "abc"
    becomes missing (NaN). A row is rejected if it has any missing value,
    alcohol <= 0, or a quality score outside 0-10.

    Returns:
        (valid_rows, rejected_rows)
    """
    out = df.copy()
    numeric_cols = [col for col in out.columns if col != "wine_type"]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    is_valid = (
        out.notna().all(axis=1)
        & (out["alcohol"] > 0)
        & out["quality"].between(0, 10)
    )
    valid = out[is_valid].copy()
    valid["quality"] = valid["quality"].astype(int)
    return valid, out[~is_valid]


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that are exact copies of an earlier row (including wine_type)."""
    return df.drop_duplicates().reset_index(drop=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Average alcohol and number of wines for each wine type and quality score."""
    summary = (
        df.groupby(["wine_type", "quality"])
        .agg(avg_alcohol=("alcohol", "mean"), wine_count=("alcohol", "size"))
        .reset_index()
    )
    summary["avg_alcohol"] = summary["avg_alcohol"].round(2)
    return summary


def transform(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """Run every transformation step on the extracted tables.

    Returns:
        (summary, stats) where stats counts rows read, rejected, and
        removed as duplicates.
    """
    combined = pd.concat(frames, ignore_index=True)
    cleaned = standardize_columns(combined)
    valid, rejected = validate(cleaned)
    deduped = remove_duplicates(valid)

    stats = {
        "rows_read": len(combined),
        "rows_rejected": len(rejected),
        "duplicates_removed": len(valid) - len(deduped),
        "rows_kept": len(deduped),
    }
    return summarize(deduped), stats


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def load(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame to CSV, creating the parent folder if needed.

    Returns:
        The path of the written file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(data_dir: str | Path, output_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    """Extract both wine files from data_dir, transform them, and load the summary.

    Returns:
        (summary, stats) where stats also includes rows_written and elapsed_seconds.
    """
    start = time.perf_counter()
    data_dir = Path(data_dir)

    frames = [extract(data_dir / filename, wine_type)
              for wine_type, filename in INPUT_FILES.items()]
    summary, stats = transform(frames)
    out_path = load(summary, Path(output_dir) / OUTPUT_FILE)

    stats["rows_written"] = len(summary)
    stats["output_file"] = str(out_path)
    stats["elapsed_seconds"] = round(time.perf_counter() - start, 3)
    return summary, stats


def main() -> None:
    """Command-line entry point: parse folder options, run, and print metrics."""
    parser = argparse.ArgumentParser(description="Wine Quality ETL pipeline")
    parser.add_argument("--data-dir", default="data", help="folder with the input CSVs")
    parser.add_argument("--output-dir", default="output", help="folder for the summary CSV")
    args = parser.parse_args()

    summary, stats = run_pipeline(args.data_dir, args.output_dir)

    print(summary.to_string(index=False))
    print("\nRun metrics")
    for key, value in stats.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
