"""商户及交互特征的作者口径、跨块统计与合并完整性测试。"""

import json

import pandas as pd
import pytest

from src import merchant_interaction_features as features
from src.basic_features import add_basic_features
from src.data_loader import OFFLINE_TEST_COLUMNS, OFFLINE_TRAIN_COLUMNS, OFFLINE_TRAIN_DTYPES
from src.user_features import attach_user_features, build_user_features


def frame(rows):
    return pd.DataFrame(rows, columns=OFFLINE_TRAIN_COLUMNS).astype(OFFLINE_TRAIN_DTYPES)


def history_data():
    return frame([
        [1, 10, None, None, 1, None, "20160101"],
        [1, 10, 100, "20:1", 0, "20160102", "20160103"],
        [1, 10, 100, "20:1", 0, "20160102", "20160103"],
        [1, 10, 101, "20:1", 10, "20160104", "20160124"],
        [1, 10, 102, "20:1", 2, "20160105", None],
        [2, 10, 103, "20:1", 3, "20160106", None],
        [3, 20, 200, "20:1", 3, "20160108", None],
        [4, 30, None, None, 4, None, "20160110"],
        [5, 40, 300, "20:1", 1, "20160111", "20160112"],
        [5, 40, 301, "20:1", 9, "20160111", "20160113"],
        [6, 50, 400, "20:1", -1, "20160111", "20160112"],
        [6, 50, 401, "20:1", None, "20160111", "20160113"],
    ])


def test_merchant_counts_rates_and_exact_distance_statistics():
    history = history_data()
    original = history.copy(deep=True)
    merchants, _ = features.build_merchant_interaction_features([history])
    expected = {
        "total_sales": 4, "sales_use_coupon": 3, "total_coupon": 5,
        "merchant_min_distance": 0, "merchant_max_distance": 10,
        "merchant_mean_distance": 10 / 3, "merchant_median_distance": 0,
        "merchant_coupon_transfer_rate": 3 / 5, "coupon_rate": 3 / 4,
    }
    for column, value in expected.items():
        assert merchants.loc[10, column] == pytest.approx(value)
    assert merchants.loc[40, "merchant_median_distance"] == 5
    assert pd.isna(merchants.loc[50, "merchant_mean_distance"])
    pd.testing.assert_frame_equal(history, original)


def test_pair_counts_and_all_four_ratios():
    _, pairs = features.build_merchant_interaction_features([history_data()])
    expected = {
        "user_merchant_buy_total": 4, "user_merchant_received": 4,
        "user_merchant_buy_use_coupon": 3, "user_merchant_any": 5,
        "user_merchant_buy_common": 1,
        "user_merchant_coupon_transfer_rate": 3 / 4,
        "user_merchant_coupon_buy_rate": 3 / 4,
        "user_merchant_rate": 4 / 5,
        "user_merchant_common_buy_rate": 1 / 4,
    }
    for column, value in expected.items():
        assert pairs.loc[(1, 10), column] == pytest.approx(value)


def test_author_missing_value_rules_before_and_after_join():
    merchants, pairs = features.build_merchant_interaction_features([history_data()])
    assert pd.isna(merchants.loc[20, "total_sales"])
    assert merchants.loc[20, "sales_use_coupon"] == 0
    assert merchants.loc[20, "merchant_coupon_transfer_rate"] == 0
    assert pd.isna(merchants.loc[20, "coupon_rate"])
    assert merchants.loc[30, "total_coupon"] == 0
    assert pd.isna(merchants.loc[30, "merchant_coupon_transfer_rate"])
    assert pd.isna(pairs.loc[(3, 20), "user_merchant_buy_total"])
    samples = pd.DataFrame({"user_id": [3, 999], "merchant_id": [20, 999]})
    result = features.attach_merchant_interaction_features(samples, merchants, pairs)
    assert result["user_merchant_buy_total"].tolist() == [0, 0]
    assert result["user_merchant_any"].tolist() == [1, 0]
    assert result["user_merchant_received"].tolist() == [1, 0]
    assert result.loc[0, "user_merchant_buy_use_coupon"] == 0
    assert pd.isna(result.loc[1, "user_merchant_buy_use_coupon"])
    assert result.loc[1, features.MERCHANT_FEATURE_COLUMNS].isna().all()


def test_pair_coupon_consumption_uses_authors_receipt_date_condition():
    history = frame([[1, 10, None, None, 1, "20160101", "20160102"]])
    merchants, pairs = features.build_merchant_interaction_features([history])
    assert merchants.loc[10, "sales_use_coupon"] == 0
    assert pairs.loc[(1, 10), "user_merchant_buy_use_coupon"] == 1


@pytest.mark.parametrize("chunksize", [1, 2, 5])
def test_chunk_boundaries_do_not_change_counts_rates_or_medians(chunksize):
    history = history_data()
    expected = features.build_merchant_interaction_features([history])
    chunks = (history.iloc[start:start+chunksize] for start in range(0, len(history), chunksize))
    actual = features.build_merchant_interaction_features(chunks)
    for a, b in zip(actual, expected):
        pd.testing.assert_frame_equal(a, b)


def test_join_preserves_duplicates_order_and_labels_without_cross_user_matching():
    merchants, pairs = features.build_merchant_interaction_features([history_data()])
    samples = pd.DataFrame({
        "user_id": [1, 999, 999, 1], "merchant_id": [10, 10, 999, 10],
        "label": [0, 1, 0, 0],
    }, index=[20, 5, 9, 3])
    original = samples.copy(deep=True)
    result = features.attach_merchant_interaction_features(samples, merchants, pairs)
    pd.testing.assert_frame_equal(result[samples.columns], original)
    assert result.loc[5, "total_sales"] == 4
    assert result.loc[5, "user_merchant_any"] == 0
    assert pd.isna(result.loc[5, "user_merchant_buy_use_coupon"])
    assert result.loc[20, "user_merchant_any"] == result.loc[3, "user_merchant_any"] == 5


def test_duplicate_keys_are_rejected():
    merchants, pairs = features.build_merchant_interaction_features([history_data()])
    samples = pd.DataFrame({"user_id": [1], "merchant_id": [10]})
    with pytest.raises(ValueError):
        features.attach_merchant_interaction_features(samples, merchants, pd.concat([pairs, pairs.iloc[[0]]]))


def test_empty_history_preserves_samples_and_only_fills_three_pair_counts():
    merchants, pairs = features.build_merchant_interaction_features([])
    result = features.attach_merchant_interaction_features(
        pd.DataFrame({"user_id": [1], "merchant_id": [10]}), merchants, pairs,
    )
    assert len(result) == 1
    assert result.loc[0, "user_merchant_any"] == 0
    assert result.loc[0, features.MERCHANT_FEATURE_COLUMNS].isna().all()


def make_inputs(tmp_path):
    input_dir, history_dir = tmp_path / "users", tmp_path / "history"
    input_dir.mkdir()
    history_dir.mkdir()
    for i, window in enumerate(features.WINDOWS, 1):
        history = history_data().iloc[:i].copy()
        history.to_csv(history_dir / f"{window.name}_history.csv", index=False, na_rep="null")
        samples = frame([
            [uid, mid, 500, "20:1", None, window.sample_start, None]
            for uid, mid in ((1, 10), (999, 10), (999, 999), (1, 10))
        ])
        if window.role == "test":
            samples = samples[OFFLINE_TEST_COLUMNS]
        else:
            samples["label"] = pd.Series([0, 1, 0, 0], dtype="Int8")
        basic = add_basic_features(samples, window.history_end)
        enriched = attach_user_features(basic, build_user_features([history]))
        enriched.to_csv(input_dir / f"{window.name}_with_user.csv", index=False, na_rep="null")
    return input_dir, history_dir


def test_file_outputs_group_isolation_schema_inputs_and_model_feature_allowlist(tmp_path):
    inputs, histories = make_inputs(tmp_path)
    before = {path: path.read_bytes() for folder in (inputs, histories) for path in folder.iterdir()}
    output = tmp_path / "offline"
    stats = features.write_offline_features(inputs, histories, output, chunksize=2)
    assert [stat["sample_rows"] for stat in stats] == [4, 4, 4]
    assert [stat["output_columns"] for stat in stats] == [47, 47, 45]
    for i in (1, 2, 3):
        result = pd.read_csv(output / f"dataset{i}_offline.csv")
        assert result.loc[0, "total_sales"] == i
        assert result.loc[3, "user_merchant_buy_total"] == i
        assert ("label" in result) == (i != 3)
    manifest = json.loads((output / "feature_columns.json").read_text(encoding="utf-8"))
    assert len(manifest["model_features"]) == len(set(manifest["model_features"])) == 40
    assert not set(manifest["model_features"]) & {"date", "label", "user_id", "merchant_id", "coupon_id", "date_received", "discount_rate"}
    assert all(path.read_bytes() == data for path, data in before.items())


def test_file_outputs_are_independent_of_chunk_size(tmp_path):
    inputs, histories = make_inputs(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    features.write_offline_features(inputs, histories, a, chunksize=1)
    features.write_offline_features(inputs, histories, b, chunksize=100)
    for path in a.iterdir():
        assert path.read_bytes() == (b / path.name).read_bytes()


def test_refuses_overwrite(tmp_path):
    inputs, histories = make_inputs(tmp_path)
    output = tmp_path / "offline"
    output.mkdir()
    with pytest.raises(FileExistsError):
        features.write_offline_features(inputs, histories, output)


def test_failure_leaves_no_partial_results(tmp_path):
    inputs, histories = make_inputs(tmp_path)
    path = histories / "dataset2_history.csv"
    history = pd.read_csv(path).rename(columns={"merchant_id": "bad_name"})
    history.to_csv(path, index=False, na_rep="null")
    output = tmp_path / "offline"
    with pytest.raises(ValueError):
        features.write_offline_features(inputs, histories, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".offline-*"))
