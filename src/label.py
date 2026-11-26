"""为线下领券记录构造 15 天核销标签，并另存为派生数据。"""

from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .config import DATA_FILES, PROJECT_ROOT
from .data_loader import OFFLINE_TRAIN_COLUMNS, iter_offline_train


DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "offline_train_labeled.csv"
LABEL_COLUMNS = [*OFFLINE_TRAIN_COLUMNS, "label"]


def build_labeled_samples(records: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of coupon receipts with a binary redemption label.

    A sample needs both a coupon ID and a receipt date. Redemption on day 0
    through day 15 (inclusive) is positive; absent or later redemption is
    negative. Original date strings, row order and duplicate records are kept.
    Records without a coupon receipt remain in the raw source for historical
    feature extraction, but are not labeled as failed redemptions here.
    """

    has_receipt = records["coupon_id"].notna() & records["date_received"].notna()
    samples = records.loc[has_receipt].copy()

    received = pd.to_datetime(samples["date_received"], format="%Y%m%d", errors="raise")
    consumed = pd.to_datetime(samples["date"], format="%Y%m%d", errors="raise")
    days_to_redeem = (consumed - received).dt.days

    # Such rows cannot describe a valid receipt/redemption pair. Stop instead
    # of silently making them positive via the author's <= 15 comparison.
    if (days_to_redeem < 0).any():
        raise ValueError("Consumption precedes receipt in a coupon sample; check dates.")

    samples["label"] = days_to_redeem.between(0, 15).fillna(False).astype("int8")
    return samples


def write_labeled_data(
    output_path: Path = DEFAULT_OUTPUT, chunksize: int = 100_000
) -> dict[str, int]:
    """Stream receipts to a new CSV with a header; never overwrite an output.

    Only the offline training file is read. A temporary file is finalized
    after every block succeeds, so a date/parse error leaves no partial CSV
    at the final output path.
    """

    if isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")

    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Output already exists; it was not overwritten: {output_path}")

    counts = {
        "source_rows": 0,
        "chunks_read": 0,
        "coupon_samples": 0,
        "excluded_rows": 0,
        "positive": 0,
        "negative": 0,
        "no_consumption": 0,
        "late_consumption": 0,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".label-", dir=output_path.parent) as temporary_dir:
        temporary_path = Path(temporary_dir) / output_path.name
        with temporary_path.open("w", encoding="utf-8", newline="") as destination:
            # Write the header even if no eligible receipt samples are found.
            pd.DataFrame(columns=LABEL_COLUMNS).to_csv(destination, index=False)
            with closing(iter_offline_train(chunksize=chunksize)) as chunks:
                for records in chunks:
                    samples = build_labeled_samples(records)
                    positive = int(samples["label"].sum())
                    no_consumption = int(samples["date"].isna().sum())

                    counts["source_rows"] += len(records)
                    counts["chunks_read"] += 1
                    counts["coupon_samples"] += len(samples)
                    counts["excluded_rows"] += len(records) - len(samples)
                    counts["positive"] += positive
                    counts["negative"] += len(samples) - positive
                    counts["no_consumption"] += no_consumption
                    counts["late_consumption"] += len(samples) - positive - no_consumption

                    samples.to_csv(
                        destination, columns=LABEL_COLUMNS, index=False,
                        header=False, na_rep="null",
                    )
                    del records, samples

        # On Windows, rename also refuses to replace an existing destination.
        temporary_path.rename(output_path)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build offline coupon receipt labels (redemption within 15 days)."
    )
    parser.add_argument(
        "--chunksize", type=int, default=100_000,
        help="maximum source rows per block (default: 100000)",
    )
    args = parser.parse_args()
    if args.chunksize <= 0:
        parser.error("--chunksize must be a positive integer")
    if not DATA_FILES["offline_train"].is_file():
        parser.error("Offline training CSV not found; check O2O_DATA_DIR.")

    try:
        counts = write_labeled_data(chunksize=args.chunksize)
    except FileExistsError as error:
        parser.error(str(error))

    for name, value in counts.items():
        print(f"{name}: {value}")
    total = counts["coupon_samples"]
    positive_rate = counts["positive"] / total if total else 0.0
    print(f"positive_rate: {positive_rate:.2%}")
    print(f"output: {DEFAULT_OUTPUT}")


if __name__ == "__main__":
    main()
