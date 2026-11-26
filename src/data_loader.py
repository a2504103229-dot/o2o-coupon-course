"""定义字段名、数据类型，以及完整读取和分块读取函数。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from .config import DATA_FILES


OFFLINE_TRAIN_COLUMNS = [
    "user_id",
    "merchant_id",
    "coupon_id",
    "discount_rate",
    "distance",
    "date_received",
    "date",
]

ONLINE_TRAIN_COLUMNS = [
    "user_id",
    "merchant_id",
    "action",
    "coupon_id",
    "discount_rate",
    "date_received",
    "date",
]

OFFLINE_TEST_COLUMNS = [
    "user_id",
    "merchant_id",
    "coupon_id",
    "discount_rate",
    "distance",
    "date_received",
]

OFFLINE_TRAIN_DTYPES = {
    "user_id": "int64",
    "merchant_id": "int64",
    "coupon_id": "Int64",
    "discount_rate": "string",
    "distance": "Float64",
    "date_received": "string",
    "date": "string",
}

ONLINE_TRAIN_DTYPES = {
    "user_id": "int64",
    "merchant_id": "int64",
    "action": "int8",
    # Online records also use the literal category "fixed" for fixed-price
    # promotions, so this field is not purely numeric.
    "coupon_id": "string",
    "discount_rate": "string",
    "date_received": "string",
    "date": "string",
}

OFFLINE_TEST_DTYPES = {
    key: value for key, value in OFFLINE_TRAIN_DTYPES.items() if key != "date"
}

# Keep parsing rules identical for full reads and chunked reads.
CSV_OPTIONS = {
    "header": None,
    "na_values": ["null"],
    "keep_default_na": True,
}


def _read_headerless_csv(
    path: Path,
    columns: list[str],
    dtypes: dict[str, str],
    nrows: int | None = None,
) -> pd.DataFrame:
    """Read a known raw CSV schema, interpreting the literal `null` as missing."""

    return pd.read_csv(
        path,
        names=columns,
        dtype=dtypes,
        nrows=nrows,
        **CSV_OPTIONS,
    )


def _iter_headerless_csv(
    path: Path,
    columns: list[str],
    dtypes: dict[str, str],
    chunksize: int,
    nrows: int | None = None,
) -> Iterator[pd.DataFrame]:
    """Yield blocks lazily; close the file when iteration finishes or is closed.

    `nrows` limits the total rows across all blocks, not the rows in each block.
    Creating the generator does not open the CSV; iteration starts the read.
    """

    if isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")

    with pd.read_csv(
        path,
        names=columns,
        dtype=dtypes,
        chunksize=chunksize,
        nrows=nrows,
        **CSV_OPTIONS,
    ) as reader:
        yield from reader


def load_offline_train(nrows: int | None = None) -> pd.DataFrame:
    """Load offline training behavior records."""

    return _read_headerless_csv(
        DATA_FILES["offline_train"],
        OFFLINE_TRAIN_COLUMNS,
        OFFLINE_TRAIN_DTYPES,
        nrows,
    )


def load_online_train(nrows: int | None = None) -> pd.DataFrame:
    """Load online training behavior records."""

    return _read_headerless_csv(
        DATA_FILES["online_train"],
        ONLINE_TRAIN_COLUMNS,
        ONLINE_TRAIN_DTYPES,
        nrows,
    )


def load_offline_test(nrows: int | None = None) -> pd.DataFrame:
    """Load the July offline prediction records."""

    return _read_headerless_csv(
        DATA_FILES["offline_test"],
        OFFLINE_TEST_COLUMNS,
        OFFLINE_TEST_DTYPES,
        nrows,
    )


def iter_offline_train(
    chunksize: int = 100_000, nrows: int | None = None
) -> Iterator[pd.DataFrame]:
    """Yield offline training blocks (default: at most 100,000 rows per block)."""

    yield from _iter_headerless_csv(
        DATA_FILES["offline_train"],
        OFFLINE_TRAIN_COLUMNS,
        OFFLINE_TRAIN_DTYPES,
        chunksize,
        nrows,
    )


def iter_online_train(
    chunksize: int = 100_000, nrows: int | None = None
) -> Iterator[pd.DataFrame]:
    """Yield online training blocks, preserving the `fixed` coupon category."""

    yield from _iter_headerless_csv(
        DATA_FILES["online_train"],
        ONLINE_TRAIN_COLUMNS,
        ONLINE_TRAIN_DTYPES,
        chunksize,
        nrows,
    )


def iter_offline_test(
    chunksize: int = 100_000, nrows: int | None = None
) -> Iterator[pd.DataFrame]:
    """Yield July offline prediction blocks."""

    yield from _iter_headerless_csv(
        DATA_FILES["offline_test"],
        OFFLINE_TEST_COLUMNS,
        OFFLINE_TEST_DTYPES,
        chunksize,
        nrows,
    )
