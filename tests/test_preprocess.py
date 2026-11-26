"""只用训练特征拟合预处理，不训练分类器、不使用标签的测试。"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import preprocess as prep


FEATURES = ["buy_total", "distance", "discount_man", "day_of_week"]


def training_frame():
    return pd.DataFrame({
        "buy_total": [1.0, np.nan, 0.0], "distance": [1.0, 3.0, np.nan],
        "discount_man": [100.0, np.nan, 20.0], "day_of_week": [1.0, 2.0, 3.0],
    })[FEATURES]


def test_zero_median_and_missing_indicators_keep_observed_zero_distinct():
    train = training_frame()
    original = train.copy(deep=True)
    pipeline = prep.make_preprocessor(FEATURES)
    values = pipeline.fit_transform(train)
    result = pd.DataFrame(values, columns=pipeline.get_feature_names_out())
    assert result["buy_total"].tolist() == [1, 0, 0]
    assert result["discount_man"].tolist() == [100, 0, 20]
    assert result["distance"].tolist() == [1, 3, 2]
    assert result["missingindicator_buy_total"].tolist() == [0, 1, 0]
    assert result["missingindicator_distance"].tolist() == [0, 0, 1]
    assert np.isfinite(values).all()
    pd.testing.assert_frame_equal(train, original)
    assert not hasattr(pipeline, "predict")
    assert not hasattr(pipeline, "predict_proba")


def test_weekday_has_seven_fixed_columns_even_with_fewer_training_categories():
    features = ["day_of_week"]
    train = pd.DataFrame({"day_of_week": [1.0, 2.0]})
    pipeline = prep.make_preprocessor(features).fit(train)
    transformed = pipeline.transform(pd.DataFrame({"day_of_week": [7.0, 1.0]}))
    assert transformed.shape == (2, 7)
    assert transformed[0].tolist() == [0, 0, 0, 0, 0, 0, 1]
    assert transformed[1].tolist() == [1, 0, 0, 0, 0, 0, 0]


def test_validation_transform_does_not_change_training_imputation_statistics():
    pipeline = prep.make_preprocessor(FEATURES).fit(training_frame())
    validation = training_frame()
    validation["distance"] = [1000.0, 9000.0, np.nan]
    result = pd.DataFrame(pipeline.transform(validation), columns=pipeline.get_feature_names_out())
    assert result["distance"].tolist() == [1000, 9000, 2]
    rules = {item["feature"]: item for item in prep.imputation_rules(pipeline, training_frame())}
    assert rules["distance"]["fill_value"] == 2


def test_all_missing_training_feature_is_kept_with_indicator():
    train = pd.DataFrame({"distance": [np.nan, np.nan]})
    pipeline = prep.make_preprocessor(["distance"]).fit(train)
    result = pipeline.transform(pd.DataFrame({"distance": [np.nan, 12.0]}))
    assert pipeline.get_feature_names_out().tolist() == ["distance", "missingindicator_distance"]
    assert result.tolist() == [[0, 1], [12, 0]]


@pytest.mark.parametrize("names", [["label"], ["date"], ["user_id"], ["distance", "distance"]])
def test_forbidden_or_duplicate_feature_names_are_rejected(names):
    with pytest.raises(ValueError):
        prep.make_preprocessor(names)


@pytest.mark.parametrize("column,value", [("distance", np.inf), ("day_of_week", 8), ("day_of_week", np.nan)])
def test_infinity_or_invalid_weekday_is_not_silently_imputed(column, value):
    frame = training_frame()
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        prep.validate_values(frame)


def make_inputs(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "feature_columns.json").write_text(json.dumps({"model_features": FEATURES}), encoding="utf-8")
    for i in (1, 2, 3):
        data = training_frame()
        if i != 1:
            data["distance"] = [1000.0, 9000.0, np.nan]
        # These non-features are intentionally unusable as numeric input.
        data["date"] = "not-an-input"
        if i != 3:
            data["label"] = "not-read-or-used"
        data.to_csv(source / f"dataset{i}_offline.csv", index=False, na_rep="null")
    return source


def test_written_outputs_only_transform_and_preserve_input_files(tmp_path):
    source = make_inputs(tmp_path)
    before = {path: path.read_bytes() for path in source.iterdir()}
    output = tmp_path / "preprocessed"
    stats = prep.write_preprocessed(source, output, chunksize=2)
    assert [item["input_rows"] for item in stats] == [3, 3, 3]
    assert [item["output_rows"] for item in stats] == [3, 3, 3]
    assert [item["missing_cells_after"] for item in stats] == [0, 0, 0]
    assert [item["used_to_fit_preprocessor"] for item in stats] == [True, False, False]
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["classifier_trained"] is False
    assert metadata["standardization_applied"] is False
    assert metadata["fit_dataset"] == "dataset1"
    restored = joblib.load(output / "preprocessor.joblib")
    for i in (1, 2, 3):
        result = pd.read_csv(output / f"dataset{i}_preprocessed.csv")
        assert result.columns.tolist() == metadata["output_features"]
        assert "label" not in result and "date" not in result
        assert np.isfinite(result.to_numpy()).all()
        if i != 1:
            assert result["distance"].tolist() == [1000, 9000, 2]
    assert len(restored.transform(training_frame())) == 3
    assert all(path.read_bytes() == content for path, content in before.items())


def test_chunk_size_does_not_change_preprocessing_results(tmp_path):
    source = make_inputs(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    prep.write_preprocessed(source, a, chunksize=1)
    prep.write_preprocessed(source, b, chunksize=100)
    for name in ("dataset1_preprocessed.csv", "dataset2_preprocessed.csv", "dataset3_preprocessed.csv",
                 "metadata.json", "summary.csv", "imputation_rules.csv"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_existing_output_is_not_overwritten(tmp_path):
    source = make_inputs(tmp_path)
    output = tmp_path / "preprocessed"
    output.mkdir()
    with pytest.raises(FileExistsError):
        prep.write_preprocessed(source, output)


def test_failed_validation_transform_does_not_publish_partial_results(tmp_path):
    source = make_inputs(tmp_path)
    path = source / "dataset2_offline.csv"
    data = pd.read_csv(path)
    data.loc[0, "day_of_week"] = 8
    data.to_csv(path, index=False, na_rep="null")
    output = tmp_path / "preprocessed"
    with pytest.raises(ValueError):
        prep.write_preprocessed(source, output, chunksize=1)
    assert not output.exists()
    assert not list(tmp_path.glob(".preprocess-*"))
