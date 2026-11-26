"""标准化参数只来自训练集、二元列保留和输出完整性测试。"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import standardize as scale


def training_frame():
    return pd.DataFrame({
        "distance": [1.0, 3.0, 5.0],
        "missingindicator_distance": [0.0, 0.0, 1.0],
        "buy_total": [10.0, 10.0, 10.0],
        "is_weekend": [0.0, 1.0, 0.0],
        "day_of_week_1.0": [1.0, 0.0, 1.0],
    })


def test_training_mean_std_constant_column_and_binary_preservation():
    train = training_frame()
    original = train.copy(deep=True)
    pipeline = scale.fit_standardizer(train)
    result = scale.apply_standardizer(train, pipeline)
    assert result.columns.tolist() == train.columns.tolist()
    assert result["distance"].mean() == pytest.approx(0, abs=1e-12)
    assert result["distance"].std(ddof=0) == pytest.approx(1)
    assert result["buy_total"].tolist() == [0, 0, 0]
    binary = scale.column_groups(train.columns.tolist())[1]
    pd.testing.assert_frame_equal(result[binary], train[binary])
    pd.testing.assert_frame_equal(train, original)
    assert not hasattr(pipeline, "predict") and not hasattr(pipeline, "predict_proba")


def test_validation_uses_training_scale_without_refitting():
    train = training_frame()
    pipeline = scale.fit_standardizer(train)
    validation = train.copy()
    validation["distance"] = [100, 200, 300]
    validation["buy_total"] = 100.0
    result = scale.apply_standardizer(validation, pipeline)
    assert result["distance"].tolist() == pytest.approx((np.array([100, 200, 300])-3)/np.std([1, 3, 5]))
    assert result["buy_total"].tolist() == [90, 90, 90]
    assert pipeline.named_steps["scale"].mean_.tolist() == [3, 10]


@pytest.mark.parametrize("column,value", [
    ("distance", np.nan), ("distance", np.inf), ("is_weekend", 2),
])
def test_nonfinite_or_nonbinary_values_are_rejected(column, value):
    data = training_frame()
    data.loc[0, column] = value
    with pytest.raises(ValueError):
        scale.fit_standardizer(data)


def test_labels_and_original_dates_are_not_allowed_features():
    with pytest.raises(ValueError):
        scale.column_groups(["distance", "label"])
    with pytest.raises(ValueError):
        scale.column_groups(["distance", "date"])


def test_numeric_schema_order_changes_are_rejected():
    train = training_frame()
    pipeline = scale.fit_standardizer(train)
    swapped = train[["buy_total", "distance", "is_weekend", "missingindicator_distance", "day_of_week_1.0"]]
    with pytest.raises(ValueError):
        scale.apply_standardizer(swapped, pipeline)


def make_inputs(tmp_path):
    source = tmp_path / "preprocessed"
    source.mkdir()
    metadata = {"output_features": training_frame().columns.tolist(), "standardization_applied": False}
    (source / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    for i in (1, 2, 3):
        frame = training_frame()
        if i != 1:
            frame["distance"] = [100, 200, 300]
        frame.to_csv(source / f"dataset{i}_preprocessed.csv", index=False)
    return source


def test_saved_scaler_shapes_source_preservation_and_no_classifier(tmp_path):
    source = make_inputs(tmp_path)
    before = {path: path.read_bytes() for path in source.iterdir()}
    output = tmp_path / "scaled"
    stats = scale.write_standardized(source, output, chunksize=2)
    assert [item["rows"] for item in stats] == [3, 3, 3]
    assert [item["used_to_fit_standardizer"] for item in stats] == [True, False, False]
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["classifier_trained"] is False
    assert metadata["standardization_applied"] is True
    assert metadata["fit_dataset"] == "dataset1"
    restored = joblib.load(output / "standardizer.joblib")
    for i in (1, 2, 3):
        result = pd.read_csv(output / f"dataset{i}_standardized.csv")
        assert result.columns.tolist() == metadata["output_features"]
        assert np.isfinite(result.to_numpy()).all()
    expected = scale.apply_standardizer(training_frame(), restored)
    actual = pd.read_csv(output / "dataset1_standardized.csv")
    assert np.allclose(actual.to_numpy(), expected.to_numpy())
    assert all(path.read_bytes() == content for path, content in before.items())


def test_chunk_size_does_not_change_results(tmp_path):
    source = make_inputs(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    scale.write_standardized(source, a, chunksize=1)
    scale.write_standardized(source, b, chunksize=100)
    for name in ("dataset1_standardized.csv", "dataset2_standardized.csv", "dataset3_standardized.csv",
                 "metadata.json", "scaling_rules.csv", "summary.csv"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_existing_results_are_not_overwritten(tmp_path):
    source = make_inputs(tmp_path)
    output = tmp_path / "scaled"
    output.mkdir()
    with pytest.raises(FileExistsError):
        scale.write_standardized(source, output)


def test_invalid_validation_leaves_no_partial_results(tmp_path):
    source = make_inputs(tmp_path)
    path = source / "dataset2_preprocessed.csv"
    data = pd.read_csv(path)
    data.loc[0, "distance"] = np.nan
    data.to_csv(path, index=False)
    output = tmp_path / "scaled"
    with pytest.raises(ValueError):
        scale.write_standardized(source, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".standardize-*"))
