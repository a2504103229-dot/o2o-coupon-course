"""用户特征口径、跨块聚合和左连接完整性测试。"""

import pandas as pd
import pytest

from src import user_features as user
from src.basic_features import add_basic_features
from src.data_loader import OFFLINE_TEST_COLUMNS, OFFLINE_TRAIN_COLUMNS, OFFLINE_TRAIN_DTYPES


def history_frame(rows):
    return pd.DataFrame(rows, columns=OFFLINE_TRAIN_COLUMNS).astype(OFFLINE_TRAIN_DTYPES)


def example_history():
    return history_frame([
        [1, 10, None, None, 1, None, "20160101"],
        [1, 10, 100, "20:1", 0, "20160102", "20160103"],
        [1, 10, 100, "20:1", 0, "20160102", "20160103"],
        [1, 20, 101, "20:1", 10, "20160104", "20160124"],
        [1, 20, 102, "20:1", 2, "20160105", None],
        [1, 20, 103, "20:1", None, "20160106", "20160110"],
        [1, 20, 104, "20:1", -1, "20160107", "20160112"],
        [2, 30, 200, "20:1", 3, "20160108", None],
        [3, 40, None, None, 4, None, "20160110"],
        [4, 50, 300, "20:1", 1, "20160111", "20160112"],
        [4, 60, 301, "20:1", 9, "20160111", "20160113"],
        [5, 70, 400, "20:1", None, "20160111", "20160112"],
    ])


def test_author_counts_rates_distances_and_intervals():
    history = example_history()
    original = history.copy(deep=True)
    table = user.build_user_features([history])
    actual = table.loc[1]
    expected = {
        "count_merchant": 2, "buy_total": 6, "buy_use_coupon": 5,
        "coupon_received": 6, "buy_use_coupon_rate": 5 / 6,
        "user_coupon_transfer_rate": 5 / 6,
        "user_min_distance": 0, "user_max_distance": 10,
        "user_mean_distance": 10 / 3, "user_median_distance": 0,
        "avg_user_date_datereceived_gap": 6.2,
        "min_user_date_datereceived_gap": 1, "max_user_date_datereceived_gap": 20,
    }
    for column, value in expected.items():
        assert actual[column] == pytest.approx(value)
    assert table.loc[4, "user_median_distance"] == 5
    assert pd.isna(table.loc[5, "user_mean_distance"])
    pd.testing.assert_frame_equal(history, original)


def test_zero_counts_and_unobserved_rates_are_distinct():
    table = user.build_user_features([example_history()])
    assert table.loc[2, "buy_total"] == 0
    assert table.loc[2, "buy_use_coupon"] == 0
    assert table.loc[2, "count_merchant"] == 0
    assert table.loc[2, "user_coupon_transfer_rate"] == 0
    assert pd.isna(table.loc[2, "buy_use_coupon_rate"])
    assert table.loc[3, "coupon_received"] == 0
    assert table.loc[3, "buy_use_coupon_rate"] == 0
    assert pd.isna(table.loc[3, "user_coupon_transfer_rate"])


@pytest.mark.parametrize("chunksize", [1, 2, 5])
def test_cross_block_merchants_counts_means_and_exact_medians(chunksize):
    history = example_history()
    expected = user.build_user_features([history])
    chunks = (history.iloc[start:start+chunksize] for start in range(0, len(history), chunksize))
    actual = user.build_user_features(chunks)
    pd.testing.assert_frame_equal(actual, expected)


def test_left_join_preserves_order_duplicates_labels_and_unseen_users():
    users = user.build_user_features([example_history()])
    samples = pd.DataFrame({"user_id": [1, 999, 1], "label": [0, 1, 0]}, index=[20, 5, 9])
    original = samples.copy(deep=True)
    featured = user.attach_user_features(samples, users)
    assert featured.index.tolist() == [20, 5, 9]
    pd.testing.assert_frame_equal(featured[samples.columns], original)
    assert featured.loc[5, user.USER_FEATURE_COLUMNS].isna().all()
    assert featured.loc[20, "buy_total"] == featured.loc[9, "buy_total"] == 6


def test_duplicate_user_feature_keys_are_rejected():
    users = user.build_user_features([example_history()])
    duplicated = pd.concat([users, users.iloc[[0]]])
    with pytest.raises(ValueError):
        user.attach_user_features(pd.DataFrame({"user_id": [1]}), duplicated)


def test_empty_history_retains_all_sample_rows_with_missing_user_features():
    users = user.build_user_features([])
    samples = pd.DataFrame({"user_id": [1, 2]})
    featured = user.attach_user_features(samples, users)
    assert len(featured) == 2
    assert featured[user.USER_FEATURE_COLUMNS].isna().all().all()


def make_inputs(tmp_path):
    basic_dir, history_dir = tmp_path / "basic", tmp_path / "history"
    basic_dir.mkdir()
    history_dir.mkdir()
    for i, window in enumerate(user.WINDOWS, 1):
        history = example_history().iloc[:i].copy()
        history.to_csv(history_dir / f"{window.name}_history.csv", index=False, na_rep="null")
        samples = history_frame([
            [uid, 10, 500, "20:1", None, window.sample_start, None]
            for uid in (1, 2, 999, 1)
        ])
        if window.role == "test":
            samples = samples[OFFLINE_TEST_COLUMNS]
        else:
            samples["label"] = pd.Series([0, 1, 0, 0], dtype="Int8")
        basic = add_basic_features(samples, window.history_end)
        basic.to_csv(basic_dir / f"{window.name}_basic.csv", index=False, na_rep="null")
    return basic_dir, history_dir


def test_saved_results_use_each_groups_history_and_preserve_inputs(tmp_path):
    basic_dir, history_dir = make_inputs(tmp_path)
    before = {path: path.read_bytes() for folder in (basic_dir, history_dir) for path in folder.iterdir()}
    output = tmp_path / "features"
    stats = user.write_user_features(basic_dir, history_dir, output, chunksize=2)
    assert [stat["sample_rows"] for stat in stats] == [4, 4, 4]
    assert [stat["samples_without_history"] for stat in stats] == [2, 2, 2]
    assert [stat["output_columns"] for stat in stats] == [29, 29, 27]
    for i in (1, 2, 3):
        result = pd.read_csv(output / f"dataset{i}_with_user.csv")
        assert result.loc[0, "buy_total"] == i
        assert result.loc[3, "buy_total"] == i
        assert result.loc[[1, 2], "buy_total"].isna().all()
        assert ("label" in result) == (i != 3)
    assert len(list(output.iterdir())) == 4
    assert all(path.read_bytes() == content for path, content in before.items())


def test_saved_results_are_independent_of_chunk_size(tmp_path):
    basic_dir, history_dir = make_inputs(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    user.write_user_features(basic_dir, history_dir, a, chunksize=1)
    user.write_user_features(basic_dir, history_dir, b, chunksize=100)
    for path in a.iterdir():
        assert path.read_bytes() == (b / path.name).read_bytes()


def test_existing_output_is_not_overwritten(tmp_path):
    basic_dir, history_dir = make_inputs(tmp_path)
    output = tmp_path / "features"
    output.mkdir()
    with pytest.raises(FileExistsError):
        user.write_user_features(basic_dir, history_dir, output)


def test_bad_history_does_not_publish_partial_results(tmp_path):
    basic_dir, history_dir = make_inputs(tmp_path)
    path = history_dir / "dataset2_history.csv"
    frame = pd.read_csv(path)
    frame = frame.rename(columns={"merchant_id": "unexpected"})
    frame.to_csv(path, index=False, na_rep="null")
    output = tmp_path / "features"
    with pytest.raises(ValueError):
        user.write_user_features(basic_dir, history_dir, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".user-*"))
