"""作者第一赛季的商户及用户–商户交互特征，各9列。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .basic_features import BASIC_FEATURE_COLUMNS
from .config import PROJECT_ROOT
from .data_loader import OFFLINE_TEST_COLUMNS, OFFLINE_TEST_DTYPES
from .data_loader import OFFLINE_TRAIN_COLUMNS, OFFLINE_TRAIN_DTYPES
from .label import LABEL_COLUMNS
from .split_data import DEFAULT_OUTPUT_DIR as HISTORY_DIR
from .split_data import WINDOWS
from .user_features import DEFAULT_OUTPUT_DIR as USER_DIR
from .user_features import USER_FEATURE_COLUMNS


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "features_offline"
MERCHANT_FEATURE_COLUMNS = [
    "total_sales", "sales_use_coupon", "total_coupon", "merchant_min_distance",
    "merchant_max_distance", "merchant_mean_distance", "merchant_median_distance",
    "merchant_coupon_transfer_rate", "coupon_rate",
]
PAIR_COUNT_COLUMNS = [
    "user_merchant_buy_total", "user_merchant_received", "user_merchant_buy_use_coupon",
    "user_merchant_any", "user_merchant_buy_common",
]
PAIR_FEATURE_COLUMNS = [*PAIR_COUNT_COLUMNS,
    "user_merchant_coupon_transfer_rate", "user_merchant_coupon_buy_rate",
    "user_merchant_rate", "user_merchant_common_buy_rate",
]
NEW_FEATURE_COLUMNS = MERCHANT_FEATURE_COLUMNS + PAIR_FEATURE_COLUMNS
# Explicitly exclude IDs, raw discount/date strings, consumption date and label.
MODEL_FEATURE_COLUMNS = ["distance", *BASIC_FEATURE_COLUMNS, *USER_FEATURE_COLUMNS, *NEW_FEATURE_COLUMNS]


def build_merchant_interaction_features(
    history_chunks: Iterable[pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate counts across blocks and reproduce the author's missing values.

    Merchant coupon consumption checks coupon_id; pair coupon consumption
    checks date_received, as in the original script. Neither uses the 15-day
    target label. Raw duplicate behavior rows contribute multiple times.
    """

    merchant_totals, pair_totals, distance_parts = None, None, []
    for history in history_chunks:
        if list(history.columns) != OFFLINE_TRAIN_COLUMNS:
            raise ValueError("Unexpected history columns.")
        if history[["user_id", "merchant_id"]].isna().any().any():
            raise ValueError("Historical user and merchant IDs cannot be missing.")
        consumed = history["date"].notna()
        coupon = history["coupon_id"].notna()
        merchant_counts = pd.DataFrame({
            "merchant_id": history["merchant_id"],
            "total_sales": consumed.astype("int64"),
            "sales_use_coupon": (consumed & coupon).astype("int64"),
            "total_coupon": coupon.astype("int64"),
        }).groupby("merchant_id", sort=False).sum()
        merchant_totals = merchant_counts if merchant_totals is None else merchant_totals.add(merchant_counts, fill_value=0)

        pair_counts = pd.DataFrame({
            "user_id": history["user_id"], "merchant_id": history["merchant_id"],
            "user_merchant_buy_total": consumed.astype("int64"),
            "user_merchant_received": coupon.astype("int64"),
            "user_merchant_buy_use_coupon": (consumed & history["date_received"].notna()).astype("int64"),
            "user_merchant_any": 1,
            "user_merchant_buy_common": (consumed & ~coupon).astype("int64"),
        }).groupby(["user_id", "merchant_id"], sort=False).sum()
        pair_totals = pair_counts if pair_totals is None else pair_totals.add(pair_counts, fill_value=0)

        known_distance = consumed & coupon & history["distance"].notna() & history["distance"].ne(-1)
        distance_parts.append(history.loc[known_distance].groupby(["merchant_id", "distance"]).size())

    if merchant_totals is None:
        merchant_totals = pd.DataFrame(columns=["total_sales", "sales_use_coupon", "total_coupon"])
        merchant_totals.index.name = "merchant_id"
    if pair_totals is None:
        pair_totals = pd.DataFrame(columns=PAIR_COUNT_COLUMNS)
        pair_totals.index = pd.MultiIndex.from_arrays([[], []], names=["user_id", "merchant_id"])
    merchants = merchant_totals.astype("Int64")
    pairs = pair_totals.astype("Int64")

    # Author leaves total_sales missing if no sale exists; the other two
    # merchant counts are filled with zero within known historical merchants.
    merchants["total_sales"] = merchants["total_sales"].where(merchants["total_sales"] > 0)
    for name in MERCHANT_FEATURE_COLUMNS[3:7]:
        merchants[name] = pd.Series(pd.NA, index=merchants.index, dtype="Float64")
    nonempty = [part for part in distance_parts if not part.empty]
    if nonempty:
        histogram = pd.concat(nonempty).groupby(level=[0, 1]).sum()
        values = histogram.rename("n").reset_index().sort_values(["merchant_id", "distance"])
        grouped = values.groupby("merchant_id", sort=False)
        total = grouped["n"].transform("sum")
        cumulative = grouped["n"].cumsum()
        lower = values.loc[cumulative >= (total + 1) // 2].groupby("merchant_id")["distance"].first()
        upper = values.loc[cumulative >= (total + 2) // 2].groupby("merchant_id")["distance"].first()
        weighted = (values["distance"] * values["n"]).groupby(values["merchant_id"]).sum()
        distance_features = {
            "merchant_min_distance": grouped["distance"].min(),
            "merchant_max_distance": grouped["distance"].max(),
            "merchant_mean_distance": weighted / grouped["n"].sum(),
            "merchant_median_distance": (lower + upper) / 2,
        }
        for name, value in distance_features.items():
            merchants[name] = value.reindex(merchants.index).astype("Float64")
    merchants["merchant_coupon_transfer_rate"] = (
        merchants["sales_use_coupon"] / merchants["total_coupon"].where(merchants["total_coupon"] > 0)
    ).astype("Float64")
    merchants["coupon_rate"] = (merchants["sales_use_coupon"] / merchants["total_sales"]).astype("Float64")

    # These are missing in the author's pair table if there are no such
    # behavior rows. They are filled later, AFTER the four ratios are computed.
    for name in ("user_merchant_buy_total", "user_merchant_received"):
        pairs[name] = pairs[name].where(pairs[name] > 0)
    ratios = {
        "user_merchant_coupon_transfer_rate": ("user_merchant_buy_use_coupon", "user_merchant_received"),
        "user_merchant_coupon_buy_rate": ("user_merchant_buy_use_coupon", "user_merchant_buy_total"),
        "user_merchant_rate": ("user_merchant_buy_total", "user_merchant_any"),
        "user_merchant_common_buy_rate": ("user_merchant_buy_common", "user_merchant_buy_total"),
    }
    for name, (numerator, denominator) in ratios.items():
        pairs[name] = (pairs[numerator] / pairs[denominator]).astype("Float64")
    return merchants[MERCHANT_FEATURE_COLUMNS].sort_index(), pairs[PAIR_FEATURE_COLUMNS].sort_index()


def attach_merchant_interaction_features(
    samples: pd.DataFrame, merchants: pd.DataFrame, pairs: pd.DataFrame,
) -> pd.DataFrame:
    """Left join without multiplying samples; reproduce author's final fills."""

    if set(NEW_FEATURE_COLUMNS) & set(samples.columns):
        raise ValueError("Merchant/pair feature columns already exist.")
    if not merchants.index.is_unique or not pairs.index.is_unique:
        raise ValueError("Historical merchant and user-merchant keys must be unique.")
    result = samples.join(merchants, on="merchant_id", how="left", sort=False, validate="many_to_one")
    result = result.join(pairs, on=["user_id", "merchant_id"], how="left", sort=False, validate="many_to_one")
    # Exact original final dataset merge behavior, including previously unseen
    # pairs: only these three fields are zero-filled. Other missing values stay.
    for name in ("user_merchant_buy_total", "user_merchant_received", "user_merchant_any"):
        result[name] = result[name].fillna(0).astype("Int64")
    return result


def write_offline_features(
    user_dir: Path = USER_DIR, history_dir: Path = HISTORY_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR, chunksize: int = 100_000,
) -> list[dict]:
    """Append the last 18 historical columns to each user-enriched sample table."""

    if isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")
    user_dir, history_dir, output_dir = map(Path, (user_dir, history_dir, output_dir))
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; not overwritten: {output_dir}")
    for window in WINDOWS:
        for path in (user_dir / f"{window.name}_with_user.csv", history_dir / f"{window.name}_history.csv"):
            if not path.is_file():
                raise FileNotFoundError(f"Input not found: {path}")

    stats = []
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".offline-", dir=output_dir.parent) as temporary_dir:
        staged = Path(temporary_dir) / "features_offline"
        staged.mkdir()
        for window in WINDOWS:
            history_rows = 0
            with pd.read_csv(
                history_dir / f"{window.name}_history.csv", dtype=OFFLINE_TRAIN_DTYPES,
                na_values=["null"], chunksize=chunksize,
            ) as reader:
                def counted_chunks():
                    nonlocal history_rows
                    for block in reader:
                        history_rows += len(block)
                        yield block
                merchants, pairs = build_merchant_interaction_features(counted_chunks())

            is_test = window.role == "test"
            original = OFFLINE_TEST_COLUMNS if is_test else LABEL_COLUMNS
            previous_features = BASIC_FEATURE_COLUMNS + USER_FEATURE_COLUMNS
            input_columns = original + previous_features
            raw_dtypes = OFFLINE_TEST_DTYPES if is_test else {**OFFLINE_TRAIN_DTYPES, "label": "Int8"}
            dtypes = {**raw_dtypes, **{name: "string" for name in previous_features}}
            rows, unseen_merchants, unseen_pairs = 0, 0, 0
            with (staged / f"{window.name}_offline.csv").open("w", encoding="utf-8", newline="") as destination:
                pd.DataFrame(columns=input_columns + NEW_FEATURE_COLUMNS).to_csv(destination, index=False)
                with pd.read_csv(
                    user_dir / f"{window.name}_with_user.csv", dtype=dtypes,
                    na_values=["null"], chunksize=chunksize,
                ) as reader:
                    for samples in reader:
                        if list(samples.columns) != input_columns:
                            raise ValueError(f"Unexpected input columns: {window.name}")
                        unseen_merchants += int((~samples["merchant_id"].isin(merchants.index)).sum())
                        keys = pd.MultiIndex.from_frame(samples[["user_id", "merchant_id"]])
                        unseen_pairs += int((~keys.isin(pairs.index)).sum())
                        featured = attach_merchant_interaction_features(samples, merchants, pairs)
                        featured.to_csv(destination, index=False, header=False, na_rep="null")
                        rows += len(featured)
                        del samples, featured, keys
            stats.append({
                "dataset": window.name, "role": window.role, "sample_rows": rows,
                "history_rows": history_rows, "history_merchants": len(merchants),
                "history_user_merchant_pairs": len(pairs),
                "samples_without_merchant_history": unseen_merchants,
                "samples_without_pair_history": unseen_pairs,
                "new_features": len(NEW_FEATURE_COLUMNS),
                "output_columns": len(input_columns) + len(NEW_FEATURE_COLUMNS),
            })
            del merchants, pairs
        pd.DataFrame(stats).to_csv(staged / "summary.csv", index=False)
        (staged / "feature_columns.json").write_text(json.dumps({
            "model_features": MODEL_FEATURE_COLUMNS,
            "label_column": "label",
            "note": "Consume only model_features as inputs. Original date and label are not input features.",
        }, indent=2), encoding="utf-8")
        staged.rename(output_dir)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Finish offline historical merchant and pair features.")
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    if args.chunksize <= 0:
        parser.error("--chunksize must be a positive integer")
    try:
        stats = write_offline_features(chunksize=args.chunksize)
    except (FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
    for stat in stats:
        print(f"[{stat['dataset']}: {stat['role']}]")
        for name in ("sample_rows", "history_merchants", "samples_without_merchant_history",
                     "samples_without_pair_history", "new_features", "output_columns"):
            print(f"{name}: {stat[name]}")
    print(f"model_feature_count: {len(MODEL_FEATURE_COLUMNS)}")
    print(f"output_dir: {DEFAULT_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
