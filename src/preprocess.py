"""仅拟合和应用缺失值处理及星期编码，不训练分类器。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import PROJECT_ROOT
from .merchant_interaction_features import DEFAULT_OUTPUT_DIR as INPUT_DIR
from .merchant_interaction_features import MODEL_FEATURE_COLUMNS, PAIR_COUNT_COLUMNS
from .split_data import WINDOWS
from .user_features import COUNT_COLUMNS


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "preprocessed"
ZERO_FILL_COLUMNS = [
    "discount_man", "discount_jian", *COUNT_COLUMNS,
    "total_sales", "sales_use_coupon", "total_coupon", *PAIR_COUNT_COLUMNS,
]


def validate_feature_names(features: list[str]) -> None:
    if not features or len(features) != len(set(features)):
        raise ValueError("Feature names must be nonempty and unique.")
    if not set(features).issubset(MODEL_FEATURE_COLUMNS):
        raise ValueError("Only the explicit numeric model features may be processed.")


def validate_values(frame: pd.DataFrame) -> None:
    if np.isinf(frame.to_numpy(dtype="float64")).any():
        raise ValueError("Input contains infinity; it is not treated as a missing value.")
    if "day_of_week" in frame and not frame["day_of_week"].isin(range(1, 8)).all():
        raise ValueError("day_of_week must be a known integer from 1 to 7.")


def make_preprocessor(features: list[str]) -> Pipeline:
    """Build a transformer-only pipeline, with no classifier or scaler.

    Imputation indicators are created for numeric fields missing in training.
    Fixed weekday categories use calendar knowledge, not validation/test data.
    Keep all-missing training columns (fill 0 + indicator) rather than dropping
    them and silently changing the feature schema.
    """

    validate_feature_names(features)
    zero_columns = [name for name in features if name in ZERO_FILL_COLUMNS]
    median_columns = [name for name in features if name not in ZERO_FILL_COLUMNS and name != "day_of_week"]
    transformers = []
    if zero_columns:
        transformers.append(("zero", SimpleImputer(
            strategy="constant", fill_value=0, add_indicator=True, keep_empty_features=True,
        ), zero_columns))
    if median_columns:
        transformers.append(("median", SimpleImputer(
            strategy="median", add_indicator=True, keep_empty_features=True,
        ), median_columns))
    if "day_of_week" in features:
        transformers.append(("weekday", OneHotEncoder(
            categories=[list(range(1, 8))], handle_unknown="error", sparse_output=False,
        ), ["day_of_week"]))
    return Pipeline([("columns", ColumnTransformer(
        transformers, remainder="drop", sparse_threshold=0.0, n_jobs=1,
        verbose_feature_names_out=False,
    ))])


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _read_options(features: list[str]) -> dict:
    # Never read labels, IDs or consumption dates into the input matrix.
    return dict(usecols=features, dtype="float64", na_values=["null"], float_precision="round_trip")


def imputation_rules(pipeline: Pipeline, training: pd.DataFrame) -> list[dict]:
    rules = []
    column_transformer = pipeline.named_steps["columns"]
    for group, transformer, columns in column_transformer.transformers_:
        if group not in ("zero", "median"):
            continue
        indicator_positions = set(transformer.indicator_.features_.tolist())
        for position, (name, fill_value) in enumerate(zip(columns, transformer.statistics_)):
            rules.append({
                "feature": name,
                "strategy": "constant_zero" if group == "zero" else "training_median",
                "fill_value": float(fill_value),
                "training_missing": int(training[name].isna().sum()),
                "missing_indicator": position in indicator_positions,
                "all_missing_in_training": bool(training[name].isna().all()),
            })
    if "day_of_week" in training:
        rules.append({
            "feature": "day_of_week", "strategy": "fixed_one_hot_1_to_7",
            "fill_value": None, "training_missing": 0, "missing_indicator": False,
            "all_missing_in_training": False,
        })
    return rules


def write_preprocessed(
    input_dir: Path = INPUT_DIR, output_dir: Path = DEFAULT_OUTPUT_DIR,
    chunksize: int = 100_000,
) -> list[dict]:
    """Fit ONLY dataset1 X, then transform the three datasets with that pipeline.

    Save numeric input matrices (no labels), a reusable fitted preprocessor,
    explicit input/output columns, learned imputation values, and row/missing
    summaries. Sources and their original labels are not changed.
    """

    if isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; not overwritten: {output_dir}")
    manifest_path = input_dir / "feature_columns.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    features = manifest["model_features"]
    validate_feature_names(features)
    sources = {window.name: input_dir / f"{window.name}_offline.csv" for window in WINDOWS}
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(f"Feature input not found: {path}")
    hashes = {name: _digest(path) for name, path in sources.items()}

    # This is learning imputation statistics, not training a prediction model.
    training = pd.read_csv(sources["dataset1"], **_read_options(features))[features]
    if training.empty:
        raise ValueError("Training features are empty.")
    validate_values(training)
    pipeline = make_preprocessor(features)
    pipeline.fit(training)  # No y, no validation data, no classifier.
    output_features = pipeline.get_feature_names_out().tolist()
    rules = imputation_rules(pipeline, training)
    del training

    stats = []
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".preprocess-", dir=output_dir.parent) as temporary_dir:
        staged = Path(temporary_dir) / "preprocessed"
        staged.mkdir()
        for window in WINDOWS:
            input_rows = output_rows = missing_before = missing_after = 0
            with (staged / f"{window.name}_preprocessed.csv").open(
                "w", encoding="utf-8", newline=""
            ) as destination:
                pd.DataFrame(columns=output_features).to_csv(destination, index=False)
                with pd.read_csv(sources[window.name], chunksize=chunksize, **_read_options(features)) as reader:
                    for block in reader:
                        block = block[features]
                        validate_values(block)
                        values = pipeline.transform(block)
                        if not np.isfinite(values).all():
                            raise ValueError("Processed features still contain missing/infinite values.")
                        if values.shape != (len(block), len(output_features)):
                            raise ValueError("Preprocessing changed row count or schema.")
                        pd.DataFrame(values, columns=output_features).to_csv(destination, index=False, header=False)
                        input_rows += len(block)
                        output_rows += len(values)
                        missing_before += int(block.isna().sum().sum())
                        missing_after += int(np.isnan(values).sum())
                        del block, values
            stats.append({
                "dataset": window.name, "role": window.role,
                "input_rows": input_rows, "output_rows": output_rows,
                "input_features": len(features), "output_features": len(output_features),
                "missing_cells_before": missing_before, "missing_cells_after": missing_after,
                "used_to_fit_preprocessor": window.name == "dataset1",
            })
        if any(_digest(sources[name]) != digest for name, digest in hashes.items()):
            raise ValueError("A source file changed during preprocessing.")

        metadata = {
            "input_features": features, "output_features": output_features,
            "fit_dataset": "dataset1", "classifier_trained": False,
            "standardization_applied": False,
            "weekday_categories": list(range(1, 8)),
            "missing_indicators": [name for name in output_features if name.startswith("missingindicator_")],
            "sklearn_version": sklearn.__version__, "source_sha256": hashes,
            "labels": "Not processed or saved here. For future modeling, read label from the same-order original dataset1/2_offline.csv.",
            "rules": rules,
        }
        joblib.dump(pipeline, staged / "preprocessor.joblib")
        (staged / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
        )
        pd.DataFrame(rules).to_csv(staged / "imputation_rules.csv", index=False, na_rep="null")
        pd.DataFrame(stats).to_csv(staged / "summary.csv", index=False)
        staged.rename(output_dir)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Impute/encode inputs only; do not train a classifier.")
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    if args.chunksize <= 0:
        parser.error("--chunksize must be a positive integer")
    try:
        stats = write_preprocessed(chunksize=args.chunksize)
    except (FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
    for stat in stats:
        print(f"[{stat['dataset']}: {stat['role']}]")
        for name in ("output_rows", "output_features", "missing_cells_before", "missing_cells_after"):
            print(f"{name}: {stat[name]}")
    print("classifier_trained: False")
    print("standardization_applied: False")
    print(f"output_dir: {DEFAULT_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
