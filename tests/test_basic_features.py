"""优惠券公式、日历规则、无结果泄漏和特征文件完整性测试。"""

import pandas as pd
import pytest

from src import basic_features as basic
from src.data_loader import OFFLINE_TEST_COLUMNS, OFFLINE_TRAIN_COLUMNS


def make_samples(discounts, dates, labeled=True):
    data = pd.DataFrame({
        "user_id": [1] * len(discounts), "merchant_id": [2] * len(discounts),
        "coupon_id": [10] * len(discounts), "discount_rate": discounts,
        "distance": [None] * len(discounts), "date_received": dates,
        "date": [None] * len(discounts),
    }, columns=OFFLINE_TRAIN_COLUMNS)
    if labeled:
        data["label"] = 0
    else:
        data = data[OFFLINE_TEST_COLUMNS]
    return data.astype({"discount_rate": "string", "date_received": "string"})


def test_discount_formulas_and_missing_threshold_for_direct_discount():
    samples = make_samples(["100:20", "20:1", "50:5", "0.8"], ["20160414"] * 4)
    original = samples.copy(deep=True)
    featured = basic.add_basic_features(samples, "20160413")
    assert featured["discount_rate_numeric"].tolist() == pytest.approx([0.8, 0.95, 0.9, 0.8])
    assert featured["is_man_jian"].tolist() == [1, 1, 1, 0]
    assert featured["discount_man"].iloc[:3].tolist() == [100, 20, 50]
    assert featured["discount_jian"].iloc[:3].tolist() == [20, 1, 5]
    assert pd.isna(featured.loc[3, "discount_man"])
    assert pd.isna(featured.loc[3, "discount_jian"])
    pd.testing.assert_frame_equal(samples, original)
    pd.testing.assert_frame_equal(featured[original.columns], original)


def test_calendar_weekend_and_month_transition():
    samples = make_samples(["20:1"] * 4, ["20160414", "20160430", "20160501", "20160502"])
    featured = basic.add_basic_features(samples, "20160413")
    assert featured["day_of_week"].tolist() == [4, 6, 7, 1]
    assert featured["is_weekend"].tolist() == [0, 1, 1, 0]
    assert featured["day_of_month"].tolist() == [14, 30, 1, 2]
    assert featured["days_distance"].tolist() == [1, 17, 18, 19]


@pytest.mark.parametrize("received,cutoff", [
    ("20160414", "20160413"), ("20160515", "20160514"), ("20160701", "20160630"),
])
def test_relative_days_use_each_groups_cutoff(received, cutoff):
    samples = make_samples(["20:1"], [received])
    assert basic.add_basic_features(samples, cutoff)["days_distance"].tolist() == [1]


def test_outcome_dates_and_labels_do_not_change_features():
    samples = make_samples(["20:1", "0.8"], ["20160414", "20160414"])
    samples.index = [9, 2]
    changed = samples.copy(deep=True)
    changed["date"] = ["20160414", "20160530"]
    changed["label"] = [1, 0]
    a = basic.add_basic_features(samples, "20160413")
    b = basic.add_basic_features(changed, "20160413")
    pd.testing.assert_frame_equal(a[basic.BASIC_FEATURE_COLUMNS], b[basic.BASIC_FEATURE_COLUMNS])
    assert a.index.tolist() == [9, 2]


@pytest.mark.parametrize("field,value", [
    ("discount_rate", None), ("date_received", None),
    ("discount_rate", "100:10:00"), ("discount_rate", "0:10"),
    ("date_received", "20160230"),
])
def test_unusable_input_fails_without_silent_conversion(field, value):
    samples = make_samples(["20:1"], ["20160414"])
    samples.loc[0, field] = value
    with pytest.raises((ValueError, TypeError)):
        basic.add_basic_features(samples, "20160413")


def make_sources(tmp_path):
    source = tmp_path / "samples"
    source.mkdir()
    for name, date, labeled in (
        ("dataset1", "20160414", True),
        ("dataset2", "20160515", True),
        ("dataset3", "20160701", False),
    ):
        data = make_samples(["20:1", "20:1", "0.8"], [date] * 3, labeled=labeled)
        data.to_csv(source / f"{name}_samples.csv", index=False, na_rep="null")
    return source


def test_output_keeps_source_columns_duplicates_and_test_without_labels(tmp_path):
    source = make_sources(tmp_path)
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    output = tmp_path / "features"
    stats = basic.write_basic_features(source, output, chunksize=1)
    assert [item["rows"] for item in stats] == [3, 3, 3]
    assert [item["output_columns"] for item in stats] == [16, 16, 14]
    train = pd.read_csv(output / "dataset1_basic.csv")
    assert train["discount_rate"].tolist() == ["20:1", "20:1", "0.8"]
    assert train["label"].tolist() == [0, 0, 0]
    test = pd.read_csv(output / "dataset3_basic.csv")
    assert "date" not in test and "label" not in test
    assert test["discount_man"].isna().tolist() == [False, False, True]
    assert {path.name: path.read_bytes() for path in source.iterdir()} == before
    assert len(list(output.iterdir())) == 4


def test_chunk_size_does_not_change_outputs(tmp_path):
    source = make_sources(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    basic.write_basic_features(source, a, chunksize=1)
    basic.write_basic_features(source, b, chunksize=100)
    for path in a.iterdir():
        assert path.read_bytes() == (b / path.name).read_bytes()


def test_refuses_overwrite(tmp_path):
    source = make_sources(tmp_path)
    output = tmp_path / "features"
    output.mkdir()
    with pytest.raises(FileExistsError):
        basic.write_basic_features(source, output)


def test_failure_does_not_publish_partial_output(tmp_path):
    source = make_sources(tmp_path)
    broken = pd.read_csv(source / "dataset2_samples.csv", dtype="string")
    broken.loc[1, "discount_rate"] = "0:10"
    broken.to_csv(source / "dataset2_samples.csv", index=False, na_rep="null")
    output = tmp_path / "features"
    with pytest.raises(ValueError):
        basic.write_basic_features(source, output, chunksize=1)
    assert not output.exists()
    assert not list(tmp_path.glob(".basic-*"))
