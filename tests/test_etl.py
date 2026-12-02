"""Automated tests for the Wine Quality ETL pipeline.

The sample files in tests/data are small and hand-written so the expected
results can be worked out by hand:

    tests/data/winequality-red.csv   (5 rows)
        row 1  alcohol 9.0   quality 5
        row 2  alcohol 10.0  quality 5
        row 3  alcohol 12.0  quality 7
        row 4  exact duplicate of row 1        -> removed as duplicate
        row 5  alcohol is blank                -> rejected

    tests/data/winequality-white.csv (3 rows)
        row 1  alcohol 11.0  quality 6
        row 2  alcohol 13.0  quality 6
        row 3  quality is "abc"                -> rejected

Expected summary:
    red   5  avg_alcohol 9.5   wine_count 2
    red   7  avg_alcohol 12.0  wine_count 1
    white 6  avg_alcohol 12.0  wine_count 2
"""

from pathlib import Path

import pandas as pd

from etl import (
    extract,
    load,
    run_pipeline,
    standardize_columns,
    transform,
    validate,
)

SAMPLE_DIR = Path(__file__).parent / "data"
RED_SAMPLE = SAMPLE_DIR / "winequality-red.csv"
WHITE_SAMPLE = SAMPLE_DIR / "winequality-white.csv"

EXPECTED_SUMMARY = [
    {"wine_type": "red", "quality": 5, "avg_alcohol": 9.5, "wine_count": 2},
    {"wine_type": "red", "quality": 7, "avg_alcohol": 12.0, "wine_count": 1},
    {"wine_type": "white", "quality": 6, "avg_alcohol": 12.0, "wine_count": 2},
]


def extract_samples() -> list[pd.DataFrame]:
    """Helper: extract both sample files the same way the pipeline does."""
    return [extract(RED_SAMPLE, "red"), extract(WHITE_SAMPLE, "white")]


# 1. Extraction -------------------------------------------------------------

def test_extract_reads_all_rows_and_adds_wine_type():
    """Red sample (5 rows, 12 columns) -> 5 rows, 13 columns, all tagged 'red'."""
    df = extract(RED_SAMPLE, "red")

    assert len(df) == 5
    assert len(df.columns) == 13
    assert "alcohol" in df.columns
    assert "quality" in df.columns
    assert (df["wine_type"] == "red").all()
    assert df.loc[0, "alcohol"] == 9.0


# 2. Transformation ---------------------------------------------------------

def test_standardize_columns_makes_snake_case():
    """'fixed acidity' -> 'fixed_acidity'; 'pH' -> 'ph'."""
    df = standardize_columns(extract(RED_SAMPLE, "red"))

    assert "fixed_acidity" in df.columns
    assert "total_sulfur_dioxide" in df.columns
    assert "ph" in df.columns
    assert not any(" " in col for col in df.columns)


def test_transform_averages_alcohol_and_counts_duplicate_once():
    """Red quality 5 = rows 9.0 and 10.0 (duplicate 9.0 dropped) -> avg 9.5, count 2."""
    summary, stats = transform(extract_samples())

    red_5 = summary[(summary["wine_type"] == "red") & (summary["quality"] == 5)]
    assert red_5["avg_alcohol"].item() == 9.5
    assert red_5["wine_count"].item() == 2
    assert stats["duplicates_removed"] == 1


# 3. Invalid or missing data ------------------------------------------------

def test_invalid_rows_are_rejected():
    """Blank alcohol (red row 5) and quality 'abc' (white row 3) are both rejected."""
    combined = standardize_columns(pd.concat(extract_samples(), ignore_index=True))
    valid, rejected = validate(combined)

    assert len(rejected) == 2
    assert len(valid) == 6
    assert valid.notna().all().all()
    assert sorted(rejected["wine_type"]) == ["red", "white"]


def test_validate_rejects_out_of_range_values():
    """Alcohol <= 0 and quality > 10 are rejected; a normal row is kept."""
    df = pd.DataFrame({
        "alcohol": [9.4, -1.0, 10.0],
        "quality": [5, 5, 11],
        "wine_type": ["red", "red", "red"],
    })
    valid, rejected = validate(df)

    assert valid["alcohol"].tolist() == [9.4]
    assert len(rejected) == 2


# 4. Loading ----------------------------------------------------------------

def test_load_writes_expected_columns_and_values(tmp_path):
    """Saved CSV has the summary columns and the same values that were passed in."""
    summary = pd.DataFrame(EXPECTED_SUMMARY)
    out_file = load(summary, tmp_path / "nested" / "wine_summary.csv")

    assert out_file.exists()
    saved = pd.read_csv(out_file)
    assert list(saved.columns) == ["wine_type", "quality", "avg_alcohol", "wine_count"]
    assert saved.to_dict("records") == EXPECTED_SUMMARY


# 5. Complete pipeline ------------------------------------------------------

def test_full_pipeline_on_sample_produces_expected_summary(tmp_path):
    """8 sample rows -> 2 rejected, 1 duplicate removed -> 3 summary rows saved."""
    summary, stats = run_pipeline(SAMPLE_DIR, tmp_path)

    saved = pd.read_csv(tmp_path / "wine_summary.csv")
    assert saved.to_dict("records") == EXPECTED_SUMMARY
    assert summary.to_dict("records") == EXPECTED_SUMMARY
    assert stats["rows_read"] == 8
    assert stats["rows_rejected"] == 2
    assert stats["duplicates_removed"] == 1
    assert stats["rows_written"] == 3
