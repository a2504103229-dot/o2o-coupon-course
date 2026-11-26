"""只标准化数值列，保留二元标记；不训练分类模型。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import PROJECT_ROOT
from .merchant_interaction_features import MODEL_FEATURE_COLUMNS
from .preprocess import DEFAULT_OUTPUT_DIR as INPUT_DIR
from .preprocess import _digest
from .split_data import WINDOWS


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "standardized"
BINARY_ORIGINAL_COLUMNS = {"is_man_jian", "is_weekend"}


def column_groups(columns: list[str]) -> tuple[list[str], list[str]]:
    """Choose columns by their meaning, not by the values in test/validation."""

    if not columns or len(columns) != len(set(columns)):
        raise ValueError("Feature names must be nonempty and unique.")
    numeric, binary = [], []
    for name in columns:
        if name in BINARY_ORIGINAL_COLUMNS:
            binary.append(name)
        elif name in MODEL_FEATURE_COLUMNS and name != "day_of_week":
            numeric.append(name)
        elif name.startswith("missingindicator_") and name.removeprefix("missingindicator_") in MODEL_FEATURE_COLUMNS:
            binary.append(name)
        elif name.startswith("day_of_week_"):
            try:
                valid = float(name.removeprefix("day_of_week_")) in range(1, 8)
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(f"Invalid weekday feature: {name}")
            binary.append(name)
        else:
            raise ValueError(f"Not an allowed preprocessed feature: {name}")
    if not numeric:
        raise ValueError("No numeric columns to standardize.")
    return numeric, binary


def validate_input(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric, binary = column_groups(frame.columns.tolist())
    if not np.isfinite(frame.to_numpy(dtype="float64")).all():
        raise ValueError("Standardization input must not have missing or infinite values.")
    if binary and not frame[binary].isin([0, 1]).all().all():
        raise ValueError("Binary/one-hot/missing-indicator columns must contain only 0 or 1.")
    return numeric, binary


def fit_standardizer(training: pd.DataFrame) -> Pipeline:
    """Fit mean/variance for numeric TRAINING columns only. No y or classifier."""

    numeric, _ = validate_input(training)
    if training.empty:
        raise ValueError("Training inputs are empty.")
    return Pipeline([("scale", StandardScaler())]).fit(training[numeric])


def apply_standardizer(frame: pd.DataFrame, pipeline: Pipeline) -> pd.DataFrame:
    """Transform numeric columns while keeping all column names/order and flags."""

    numeric, _ = validate_input(frame)
    if numeric != pipeline.feature_names_in_.tolist():
        raise ValueError("Numeric feature names/order differ from the training schema.")
    result = frame.copy()
    result[numeric] = pipeline.transform(frame[numeric])
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Standardization produced a nonfinite value.")
    return result


def write_standardized(
    input_dir: Path = INPUT_DIR, output_dir: Path = DEFAULT_OUTPUT_DIR,
    chunksize: int = 100_000,
) -> list[dict]:
    """Fit dataset1's numeric scale, then apply it to all three input matrices."""

    if isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; not overwritten: {output_dir}")
    source_metadata = input_dir / "metadata.json"
    metadata = json.loads(source_metadata.read_text(encoding="utf-8"))
    if metadata.get("standardization_applied", False):
        raise ValueError("Source metadata says standardization was already applied.")
    features = metadata["output_features"]
    numeric, binary = column_groups(features)
    sources = {w.name: input_dir / f"{w.name}_preprocessed.csv" for w in WINDOWS}
    hashes = {name: _digest(path) for name, path in sources.items()}

    read_options = dict(dtype="float64", float_precision="round_trip")
    training = pd.read_csv(sources["dataset1"], **read_options)
    if training.columns.tolist() != features:
        raise ValueError("Training columns differ from preprocessing metadata.")
    pipeline = fit_standardizer(training)
    scale = pipeline.named_steps["scale"]
    del training
    rules = [{
        "feature": name, "training_mean": float(mean), "training_variance": float(variance),
        "training_std_ddof0": float(np.sqrt(variance)), "scale_used": float(used),
        "constant_in_training": bool(variance == 0),
    } for name, mean, variance, used in zip(numeric, scale.mean_, scale.var_, scale.scale_)]

    stats = []
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".standardize-", dir=output_dir.parent) as temporary_dir:
        staged = Path(temporary_dir) / "standardized"
        staged.mkdir()
        for window in WINDOWS:
            rows = 0
            with (staged / f"{window.name}_standardized.csv").open(
                "w", encoding="utf-8", newline=""
            ) as destination:
                pd.DataFrame(columns=features).to_csv(destination, index=False)
                with pd.read_csv(sources[window.name], chunksize=chunksize, **read_options) as reader:
                    for block in reader:
                        if block.columns.tolist() != features:
                            raise ValueError(f"Column schema changed: {window.name}")
                        result = apply_standardizer(block, pipeline)
                        if len(result) != len(block):
                            raise ValueError("Standardization changed the row count.")
                        result.to_csv(destination, index=False, header=False)
                        rows += len(result)
                        del block, result
            stats.append({
                "dataset": window.name, "role": window.role, "rows": rows,
                "columns": len(features), "scaled_columns": len(numeric),
                "unchanged_binary_columns": len(binary),
                "used_to_fit_standardizer": window.name == "dataset1",
            })
        if any(_digest(sources[name]) != digest for name, digest in hashes.items()):
            raise ValueError("A preprocessed input changed during standardization.")
        joblib.dump(pipeline, staged / "standardizer.joblib")
        (staged / "metadata.json").write_text(json.dumps({
            "input_features": features, "output_features": features,
            "scaled_columns": numeric, "unchanged_binary_columns": binary,
            "fit_dataset": "dataset1", "classifier_trained": False,
            "standardization_applied": True, "formula": "(x - training_mean) / scale_used",
            "variance_ddof": 0,
            "constant_rule": "StandardScaler uses scale 1 when training variance is zero.",
            "sklearn_version": sklearn.__version__, "source_sha256": hashes,
            "source_metadata_sha256": _digest(source_metadata),
            "reuse": "Use apply_standardizer(frame, loaded_standardizer) to retain the binary columns and original column order.",
            "labels": metadata.get("labels", "Labels remain in the original offline feature tables, in the same row order."),
            "rules": rules,
        }, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        pd.DataFrame(rules).to_csv(staged / "scaling_rules.csv", index=False)
        pd.DataFrame(stats).to_csv(staged / "summary.csv", index=False)
        staged.rename(output_dir)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Standardize numeric inputs only; no classifier training.")
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    if args.chunksize <= 0:
        parser.error("--chunksize must be a positive integer")
    try:
        stats = write_standardized(chunksize=args.chunksize)
    except (FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
    for stat in stats:
        print(f"[{stat['dataset']}: {stat['role']}]")
        for name in ("rows", "columns", "scaled_columns", "unchanged_binary_columns"):
            print(f"{name}: {stat[name]}")
    print("classifier_trained: False")
    print(f"output_dir: {DEFAULT_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
