"""分块检查数据，默认只检查每个文件的前 1,000 行。"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

import pandas as pd

from .config import validate_data_files
from .data_loader import iter_offline_test, iter_offline_train, iter_online_train


ChunkLoader = Callable[[int, int | None], Iterator[pd.DataFrame]]


def positive_integer(value: str) -> int:
    """Argparse converter that accepts only positive integers."""

    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("rows must be a positive integer")
    return parsed


def summarize_sample(
    name: str,
    path: Path,
    loader: ChunkLoader,
    rows: int | None,
    chunksize: int = 100_000,
) -> None:
    """Accumulate row and missing-value counts without keeping prior blocks."""

    total_rows = 0
    chunks_read = 0
    columns: list[str] = []
    missing: dict[str, int] = {}
    with closing(loader(chunksize, rows)) as chunks:
        for frame in chunks:
            if not columns:
                columns = list(frame.columns)
                missing = dict.fromkeys(columns, 0)
            total_rows += len(frame)
            chunks_read += 1
            for column, count in frame.isna().sum().items():
                missing[column] += int(count)
            # Do not retain this block while the next one is being read.
            del frame

    missing_summary = ", ".join(
        f"{column}={count}" for column, count in missing.items() if count
    ) or "none"

    scope = "total" if rows is None else "sample"
    print(f"[{name}]")
    print(f"file_size_mb: {path.stat().st_size / (1024 ** 2):.2f}")
    print(f"{scope}_rows: {total_rows}")
    print(f"chunks_read: {chunks_read}")
    print(f"columns: {len(columns)} ({', '.join(columns)})")
    print(f"{scope}_missing: {missing_summary}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check row and missing-value counts in O2O CSV files in blocks."
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--rows",
        type=positive_integer,
        default=1000,
        help="number of rows to read from each file (default: 1000)",
    )
    scope.add_argument(
        "--all",
        action="store_true",
        help="explicitly scan every row of each file instead of a sample",
    )
    parser.add_argument(
        "--chunksize",
        type=positive_integer,
        default=100_000,
        help="maximum rows per block (default: 100000)",
    )
    args = parser.parse_args()

    files = validate_data_files()
    checks: list[tuple[str, Path, ChunkLoader]] = [
        ("offline_train", files["offline_train"], iter_offline_train),
        ("online_train", files["online_train"], iter_online_train),
        ("offline_test", files["offline_test"], iter_offline_test),
    ]

    for name, path, loader in checks:
        summarize_sample(name, path, loader, None if args.all else args.rows, args.chunksize)


if __name__ == "__main__":
    main()
