"""按作者第一赛季口径聚合用户历史行为，再补到各组样本上。"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .basic_features import BASIC_FEATURE_COLUMNS
from .basic_features import DEFAULT_OUTPUT_DIR as BASIC_DIR
from .config import PROJECT_ROOT
from .data_loader import OFFLINE_TEST_COLUMNS, OFFLINE_TEST_DTYPES
from .data_loader import OFFLINE_TRAIN_COLUMNS, OFFLINE_TRAIN_DTYPES
from .label import LABEL_COLUMNS
from .split_data import DEFAULT_OUTPUT_DIR as HISTORY_DIR
from .split_data import WINDOWS


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "features_user"
COUNT_COLUMNS = ["count_merchant", "buy_use_coupon", "buy_total", "coupon_received"]
USER_FEATURE_COLUMNS = [
    "count_merchant", "user_min_distance", "user_max_distance", "user_mean_distance",
    "user_median_distance", "buy_use_coupon", "buy_total", "coupon_received",
    "avg_user_date_datereceived_gap", "min_user_date_datereceived_gap",
    "max_user_date_datereceived_gap", "buy_use_coupon_rate", "user_coupon_transfer_rate",
]


def build_user_features(history_chunks: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Return one row per historical user, indexed by user_id.

    Counts and gap sums are combined across blocks before calculating rates
    and averages. Distances are aggregated as weighted value counts to obtain
    an exact cross-block median, not the mean of block medians. Consumed
    user/merchant pairs are deduplicated across blocks for count_merchant.
    """

    totals = None
    merchant_parts, distance_parts, gap_parts = [], [], []
    for history in history_chunks:
        if list(history.columns) != OFFLINE_TRAIN_COLUMNS:
            raise ValueError("Unexpected history columns.")
        if history["user_id"].isna().any():
            raise ValueError("Historical user_id cannot be missing.")
        consumed = history["date"].notna()
        has_coupon = history["coupon_id"].notna()
        used_coupon = consumed & has_coupon
        counts = pd.DataFrame({
            "user_id": history["user_id"],
            "buy_total": consumed.astype("int64"),
            "buy_use_coupon": used_coupon.astype("int64"),
            "coupon_received": has_coupon.astype("int64"),
        }).groupby("user_id", sort=False).sum()
        totals = counts if totals is None else totals.add(counts, fill_value=0)

        merchant_parts.append(
            history.loc[consumed, ["user_id", "merchant_id"]].drop_duplicates()
        )
        known_distance = used_coupon & history["distance"].notna() & history["distance"].ne(-1)
        distance_parts.append(
            history.loc[known_distance].groupby(["user_id", "distance"]).size()
        )
        dated = history.loc[consumed & history["date_received"].notna()]
        if not dated.empty:
            gaps = (
                pd.to_datetime(dated["date"], format="%Y%m%d", errors="raise")
                - pd.to_datetime(dated["date_received"], format="%Y%m%d", errors="raise")
            ).dt.days
            gap_parts.append(pd.DataFrame({
                "user_id": dated["user_id"], "gap": gaps,
            }).groupby("user_id")["gap"].agg(["sum", "count", "min", "max"]))

    if totals is None:
        totals = pd.DataFrame(columns=["buy_total", "buy_use_coupon", "coupon_received"])
        totals.index.name = "user_id"
    result = totals.astype("Int64")
    pairs = pd.concat(merchant_parts, ignore_index=True) if merchant_parts else pd.DataFrame()
    if not pairs.empty:
        merchants = pairs.drop_duplicates().groupby("user_id").size()
        result["count_merchant"] = merchants.reindex(result.index).fillna(0).astype("Int64")
    else:
        result["count_merchant"] = pd.Series(0, index=result.index, dtype="Int64")

    for name in USER_FEATURE_COLUMNS:
        if name not in result:
            result[name] = pd.Series(pd.NA, index=result.index, dtype="Float64")

    nonempty_distances = [part for part in distance_parts if not part.empty]
    if nonempty_distances:
        histogram = pd.concat(nonempty_distances).groupby(level=[0, 1]).sum()
        values = histogram.rename("n").reset_index().sort_values(["user_id", "distance"])
        group = values.groupby("user_id", sort=False)
        total = group["n"].transform("sum")
        cumulative = group["n"].cumsum()
        lower = values.loc[cumulative >= (total + 1) // 2].groupby("user_id")["distance"].first()
        upper = values.loc[cumulative >= (total + 2) // 2].groupby("user_id")["distance"].first()
        weighted_sum = (values["distance"] * values["n"]).groupby(values["user_id"]).sum()
        result["user_min_distance"] = group["distance"].min().reindex(result.index).astype("Float64")
        result["user_max_distance"] = group["distance"].max().reindex(result.index).astype("Float64")
        result["user_mean_distance"] = (weighted_sum / group["n"].sum()).reindex(result.index).astype("Float64")
        result["user_median_distance"] = ((lower + upper) / 2).reindex(result.index).astype("Float64")

    if gap_parts:
        gaps = pd.concat(gap_parts).groupby(level=0).agg({
            "sum": "sum", "count": "sum", "min": "min", "max": "max",
        })
        result["avg_user_date_datereceived_gap"] = (gaps["sum"] / gaps["count"]).reindex(result.index).astype("Float64")
        result["min_user_date_datereceived_gap"] = gaps["min"].reindex(result.index).astype("Int64")
        result["max_user_date_datereceived_gap"] = gaps["max"].reindex(result.index).astype("Int64")

    # Missing/zero denominators stay missing, as in the author's unobserved
    # rates. Counts are zero for known users without that behavior. A sample
    # user absent from history will instead get missing values on the join.
    for denominator, name in (
        ("buy_total", "buy_use_coupon_rate"),
        ("coupon_received", "user_coupon_transfer_rate"),
    ):
        result[name] = (
            result["buy_use_coupon"] / result[denominator].where(result[denominator] > 0)
        ).astype("Float64")
    return result[USER_FEATURE_COLUMNS].sort_index()


def attach_user_features(samples: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    """Left join unique historical user rows, retaining sample order/duplicates."""

    if set(USER_FEATURE_COLUMNS) & set(samples.columns):
        raise ValueError("User feature columns already exist in samples.")
    if not users.index.is_unique:
        raise ValueError("User feature table must have one row per user.")
    return samples.join(users, on="user_id", how="left", sort=False, validate="many_to_one")


def write_user_features(
    basic_dir: Path = BASIC_DIR, history_dir: Path = HISTORY_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR, chunksize: int = 100_000,
) -> list[dict]:
    """For each group, aggregate its own history and append 13 user features."""

    if isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")
    basic_dir, history_dir, output_dir = map(Path, (basic_dir, history_dir, output_dir))
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; not overwritten: {output_dir}")
    for window in WINDOWS:
        for path in (basic_dir / f"{window.name}_basic.csv", history_dir / f"{window.name}_history.csv"):
            if not path.is_file():
                raise FileNotFoundError(f"Input file not found: {path}")

    stats = []
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".user-", dir=output_dir.parent) as temporary_dir:
        staged = Path(temporary_dir) / "features_user"
        staged.mkdir()
        for window in WINDOWS:
            history_rows = 0
            with pd.read_csv(
                history_dir / f"{window.name}_history.csv", dtype=OFFLINE_TRAIN_DTYPES,
                na_values=["null"], keep_default_na=True, chunksize=chunksize,
            ) as reader:
                def counted_chunks():
                    nonlocal history_rows
                    for chunk in reader:
                        history_rows += len(chunk)
                        yield chunk
                users = build_user_features(counted_chunks())

            is_test = window.role == "test"
            original_columns = OFFLINE_TEST_COLUMNS if is_test else LABEL_COLUMNS
            input_columns = [*original_columns, *BASIC_FEATURE_COLUMNS]
            raw_dtypes = OFFLINE_TEST_DTYPES if is_test else {**OFFLINE_TRAIN_DTYPES, "label": "Int8"}
            # Existing basic features are copied as text to preserve their
            # serialized values; only the newly appended columns are computed.
            dtypes = {**raw_dtypes, **{name: "string" for name in BASIC_FEATURE_COLUMNS}}
            sample_rows, unseen_rows = 0, 0
            with (staged / f"{window.name}_with_user.csv").open(
                "w", encoding="utf-8", newline=""
            ) as destination:
                pd.DataFrame(columns=input_columns + USER_FEATURE_COLUMNS).to_csv(destination, index=False)
                with pd.read_csv(
                    basic_dir / f"{window.name}_basic.csv", dtype=dtypes,
                    na_values=["null"], keep_default_na=True, chunksize=chunksize,
                ) as reader:
                    for samples in reader:
                        if list(samples.columns) != input_columns:
                            raise ValueError(f"Unexpected basic feature columns: {window.name}")
                        unseen_rows += int((~samples["user_id"].isin(users.index)).sum())
                        featured = attach_user_features(samples, users)
                        featured.to_csv(destination, index=False, header=False, na_rep="null")
                        sample_rows += len(featured)
                        del samples, featured
            stats.append({
                "dataset": window.name, "role": window.role, "history_rows": history_rows,
                "history_users": len(users), "sample_rows": sample_rows,
                "samples_without_history": unseen_rows, "new_user_features": len(USER_FEATURE_COLUMNS),
                "output_columns": len(input_columns) + len(USER_FEATURE_COLUMNS),
            })
            del users
        pd.DataFrame(stats).to_csv(staged / "summary.csv", index=False)
        staged.rename(output_dir)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Append historical user features to O2O samples.")
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    if args.chunksize <= 0:
        parser.error("--chunksize must be a positive integer")
    try:
        stats = write_user_features(chunksize=args.chunksize)
    except (FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
    for stat in stats:
        print(f"[{stat['dataset']}: {stat['role']}]")
        for name in ("sample_rows", "history_users", "samples_without_history", "new_user_features", "output_columns"):
            print(f"{name}: {stat[name]}")
    print(f"output_dir: {DEFAULT_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
