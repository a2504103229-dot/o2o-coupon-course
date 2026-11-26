"""时间窗口边界、作者历史筛选条件，以及落盘完整性测试。"""

import pandas as pd
import pytest

from src import split_data as split
from src.config import DATA_FILES
from src.data_loader import OFFLINE_TEST_COLUMNS, OFFLINE_TRAIN_COLUMNS
from src.label import build_labeled_samples


def frame(rows):
    return pd.DataFrame(rows, columns=OFFLINE_TRAIN_COLUMNS).astype({
        "coupon_id": "Int64", "discount_rate": "string", "distance": "Float64",
        "date_received": "string", "date": "string",
    })


def test_author_sample_boundaries():
    records = pd.DataFrame({"date_received": pd.Series([
        "20160413", "20160414", "20160514", "20160515", "20160615",
        "20160616", "20160701", "20160731", "20160801", None,
    ], dtype="string")})
    assert split.select_samples(records, split.WINDOWS[0]).index.tolist() == [1, 2]
    assert split.select_samples(records, split.WINDOWS[1]).index.tolist() == [3, 4]
    assert split.select_samples(records, split.WINDOWS[2]).index.tolist() == [6, 7]


def test_history_uses_consumption_date_or_missing_consumption_receipt_date():
    records = frame([
        [1, 2, 10, "20:1", 1, "20151231", "20160101"],  # Start included by consumption.
        [1, 2, 10, "20:1", 1, "20160401", "20160413"],  # End included.
        [1, 2, 10, "20:1", 1, "20160401", "20160414"],  # Later consumption excluded.
        [1, 2, 10, "20:1", 1, "20160101", None],
        [1, 2, 10, "20:1", 1, "20160413", None],
        [1, 2, 10, "20:1", 1, "20160414", None],
        [1, 2, None, None, 1, None, "20160205"],  # Ordinary purchase is included.
        [1, 2, None, None, None, None, None],
        [1, 2, None, None, 1, None, "20151231"],
    ])
    original = records.copy(deep=True)
    result = split.select_history(records, split.WINDOWS[0])
    assert result.index.tolist() == [0, 1, 3, 4, 6]
    pd.testing.assert_frame_equal(records, original)


def test_windows_keep_the_original_training_end_date():
    assert split.WINDOWS[0].sample_end == "20160514"
    assert split.WINDOWS[1].sample_start == "20160515"
    assert split.WINDOWS[2].history_start == "20160315"


def make_sources(tmp_path, monkeypatch):
    offline = frame([
        [1, 2, None, None, 1, None, "20160105"],
        [1, 2, 10, "20:1", 1, "20160414", "20160429"],
        [1, 2, 10, "20:1", 1, "20160414", "20160429"],  # Duplicate kept.
        [1, 2, 10, "20:1", 1, "20160514", None],
        [1, 2, 10, "20:1", 1, "20160515", "20160516"],
        [1, 2, 10, "20:1", 1, "20160615", None],
    ])
    test = frame([
        [1, 2, 10, "20:1", 1, "20160701", None],
        [1, 2, 10, "20:1", 1, "20160731", None],
    ])[OFFLINE_TEST_COLUMNS]
    raw_path, test_path, labeled_path = (tmp_path / f"{name}.csv" for name in ("raw", "test", "labeled"))
    offline.to_csv(raw_path, index=False, header=False, na_rep="null")
    test.to_csv(test_path, index=False, header=False, na_rep="null")
    build_labeled_samples(offline).to_csv(labeled_path, index=False, na_rep="null")
    monkeypatch.setitem(DATA_FILES, "offline_train", raw_path)
    monkeypatch.setitem(DATA_FILES, "offline_test", test_path)
    return labeled_path


def test_saved_splits_keep_labels_duplicates_and_test_schema(tmp_path, monkeypatch):
    source = make_sources(tmp_path, monkeypatch)
    output = tmp_path / "splits"
    stats = split.write_time_splits(source, output, chunksize=2)
    assert [stat["sample_rows"] for stat in stats] == [3, 2, 2]
    assert [stat["history_rows"] for stat in stats] == [1, 3, 5]
    assert [stat["positive"] for stat in stats] == [2, 1, None]
    assert [stat["negative"] for stat in stats] == [1, 1, None]
    train = pd.read_csv(output / "dataset1_samples.csv")
    assert train["label"].tolist() == [1, 1, 0]
    assert train["discount_rate"].tolist() == ["20:1"] * 3
    assert list(pd.read_csv(output / "dataset3_samples.csv").columns) == OFFLINE_TEST_COLUMNS
    assert list(pd.read_csv(output / "dataset1_history.csv").columns) == OFFLINE_TRAIN_COLUMNS
    assert len(list(output.iterdir())) == 7


def test_changing_chunk_size_does_not_change_results(tmp_path, monkeypatch):
    source = make_sources(tmp_path, monkeypatch)
    a, b = tmp_path / "small", tmp_path / "large"
    split.write_time_splits(source, a, chunksize=1)
    split.write_time_splits(source, b, chunksize=4)
    for path in a.iterdir():
        assert path.read_bytes() == (b / path.name).read_bytes()


def test_existing_output_is_not_overwritten(tmp_path, monkeypatch):
    source = make_sources(tmp_path, monkeypatch)
    output = tmp_path / "splits"
    output.mkdir()
    sentinel = output / "existing.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        split.write_time_splits(source, output)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_invalid_labeled_input_leaves_no_partial_splits(tmp_path, monkeypatch):
    source = make_sources(tmp_path, monkeypatch)
    labeled = pd.read_csv(source)
    labeled.loc[0, "label"] = 2
    labeled.to_csv(source, index=False, na_rep="null")
    with pytest.raises(ValueError, match="labels must be 0 or 1"):
        split.write_time_splits(source, tmp_path / "splits", chunksize=1)
    assert not (tmp_path / "splits").exists()
    assert not list(tmp_path.glob(".split-*"))
