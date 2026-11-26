"""从 samples 自身生成优惠券与领券时间特征；本阶段不读取 history。"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .config import PROJECT_ROOT
from .data_loader import OFFLINE_TEST_COLUMNS, OFFLINE_TEST_DTYPES, OFFLINE_TRAIN_DTYPES
from .label import LABEL_COLUMNS
from .split_data import DEFAULT_OUTPUT_DIR as SPLIT_DIR
from .split_data import WINDOWS


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "features_basic"

# Only receipt-time information is used, never consumption dates or labels.
BASIC_FEATURE_COLUMNS = [
    "is_man_jian", "discount_man", "discount_jian", "discount_rate_numeric",
    "day_of_week", "day_of_month", "days_distance", "is_weekend",
]


def add_basic_features(samples: pd.DataFrame, history_end: str) -> pd.DataFrame:
    """Add the author's discount/calendar features without changing source columns.

    Direct discounts have no threshold/reduction, so those values stay missing.
    Row order and duplicates are kept. `history_end` is the configured cutoff
    date, not a history file. No consumption date or label is used to compute
    features; these are only retained for later auditing.
    """

    if set(BASIC_FEATURE_COLUMNS) & set(samples.columns):
        raise ValueError("Basic feature columns already exist in the input.")
    if samples[["discount_rate", "date_received"]].isna().any().any():
        raise ValueError("Coupon samples require a discount and receipt date.")

    result = samples.copy()
    text = samples["discount_rate"].astype("string")
    parts = text.str.partition(":")
    full_reduction = parts[1].eq(":")
    threshold = pd.to_numeric(parts[0].where(full_reduction), errors="raise").astype("Int64")
    reduction = pd.to_numeric(parts[2].where(full_reduction), errors="raise").astype("Int64")
    if threshold.eq(0).any():
        raise ValueError("A full-reduction threshold cannot be zero.")

    rate = pd.to_numeric(text.where(~full_reduction), errors="raise").astype("Float64")
    rate.loc[full_reduction] = (
        1.0 - reduction.loc[full_reduction] / threshold.loc[full_reduction]
    )
    result["is_man_jian"] = full_reduction.astype("int8")
    result["discount_man"] = threshold
    result["discount_jian"] = reduction
    result["discount_rate_numeric"] = rate

    received = pd.to_datetime(samples["date_received"], format="%Y%m%d", errors="raise")
    cutoff = pd.to_datetime(history_end, format="%Y%m%d", errors="raise")
    result["day_of_week"] = (received.dt.dayofweek + 1).astype("int8")
    result["day_of_month"] = received.dt.day.astype("int8")
    result["days_distance"] = (received - cutoff).dt.days.astype("int64")
    result["is_weekend"] = result["day_of_week"].isin([6, 7]).astype("int8")
    return result


def write_basic_features(
    input_dir: Path = SPLIT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    chunksize: int = 100_000,
) -> list[dict]:
    """Read three samples files, append features, and save new CSVs atomically."""

    if isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; not overwritten: {output_dir}")
    for window in WINDOWS:
        source = input_dir / f"{window.name}_samples.csv"
        if not source.is_file():
            raise FileNotFoundError(f"Sample file not found: {source}")

    stats = []
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".basic-", dir=output_dir.parent) as temporary_dir:
        staged = Path(temporary_dir) / "features_basic"
        staged.mkdir()
        for window in WINDOWS:
            is_test = window.role == "test"
            input_columns = OFFLINE_TEST_COLUMNS if is_test else LABEL_COLUMNS
            output_columns = [*input_columns, *BASIC_FEATURE_COLUMNS]
            dtypes = OFFLINE_TEST_DTYPES if is_test else {**OFFLINE_TRAIN_DTYPES, "label": "Int8"}
            source = input_dir / f"{window.name}_samples.csv"
            rows = 0
            with (staged / f"{window.name}_basic.csv").open(
                "w", encoding="utf-8", newline=""
            ) as destination:
                pd.DataFrame(columns=output_columns).to_csv(destination, index=False)
                with pd.read_csv(
                    source, dtype=dtypes, na_values=["null"], keep_default_na=True,
                    chunksize=chunksize,
                ) as reader:
                    for samples in reader:
                        if list(samples.columns) != input_columns:
                            raise ValueError(f"Unexpected sample columns: {window.name}")
                        if not samples["date_received"].between(
                            window.sample_start, window.sample_end
                        ).fillna(False).all():
                            raise ValueError(f"Receipt date outside the sample window: {window.name}")
                        if not is_test and not samples["label"].isin([0, 1]).all():
                            raise ValueError(f"Missing or invalid label: {window.name}")
                        featured = add_basic_features(samples, window.history_end)
                        featured.to_csv(destination, index=False, header=False, na_rep="null")
                        rows += len(featured)
                        del samples, featured
            stats.append({
                "dataset": window.name, "role": window.role, "rows": rows,
                "input_columns": len(input_columns),
                "new_feature_columns": len(BASIC_FEATURE_COLUMNS),
                "output_columns": len(output_columns),
            })

        pd.DataFrame(stats).to_csv(staged / "summary.csv", index=False)
        staged.rename(output_dir)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build coupon and receipt calendar features.")
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    if args.chunksize <= 0:
        parser.error("--chunksize must be a positive integer")
    try:
        stats = write_basic_features(chunksize=args.chunksize)
    except (FileExistsError, FileNotFoundError) as error:
        parser.error(str(error))
    for stat in stats:
        print(f"[{stat['dataset']}: {stat['role']}]")
        print(f"rows: {stat['rows']}")
        print(f"new_features: {stat['new_feature_columns']}")
        print(f"total_columns: {stat['output_columns']}")
    print(f"output_dir: {DEFAULT_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
