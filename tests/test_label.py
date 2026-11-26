"""Label boundaries and output behavior, tested with synthetic records."""

import pandas as pd
import pytest

from src import label
from src.data_loader import OFFLINE_TRAIN_COLUMNS


def make_records(receipts: list[tuple]) -> pd.DataFrame:
    """Each tuple is (coupon_id, receipt date, consumption date)."""

    rows = [
        [1, 2, coupon, "100:20" if coupon is not None else None, None, received, consumed]
        for coupon, received, consumed in receipts
    ]
    frame = pd.DataFrame(rows, columns=OFFLINE_TRAIN_COLUMNS)
    return frame.astype({
        "coupon_id": "Int64", "discount_rate": "string", "distance": "Float64",
        "date_received": "string", "date": "string",
    })


def test_label_boundaries_and_month_transition():
    records = make_records([
        (10, "20160425", "20160425"),  # Day 0.
        (10, "20160425", "20160510"),  # Day 15, across a month boundary.
        (10, "20160425", "20160511"),  # Day 16.
        (10, "20160425", None),
    ])
    original = records.copy(deep=True)
    result = label.build_labeled_samples(records)
    assert result["label"].tolist() == [1, 1, 0, 0]
    assert str(result["label"].dtype) == "int8"
    pd.testing.assert_frame_equal(records, original)


def test_nonreceipt_records_are_excluded_and_duplicates_preserved():
    records = make_records([
        (None, None, "20160501"),
        (10, None, "20160501"),
        (10, "20160425", None),
        (10, "20160425", None),
    ])
    result = label.build_labeled_samples(records)
    assert result.index.tolist() == [2, 3]
    assert result["label"].tolist() == [0, 0]


def test_block_without_receipts():
    records = make_records([(None, None, "20160501")])
    result = label.build_labeled_samples(records)
    assert result.empty
    assert "label" in result.columns


@pytest.mark.parametrize("consumed", ["20160424", "20160230"])
def test_invalid_date_pair_is_not_silently_labeled(consumed):
    records = make_records([(10, "20160425", consumed)])
    with pytest.raises(ValueError):
        label.build_labeled_samples(records)


def test_chunked_output_counts_and_format(tmp_path, monkeypatch):
    blocks = [
        make_records([(None, None, "20160501")]),
        make_records([(10, "20160425", "20160510"), (10, "20160425", None)]),
        make_records([(10, "20160425", "20160511")]),
    ]
    def simulated_chunks(**kwargs):
        yield from blocks
    monkeypatch.setattr(label, "iter_offline_train", simulated_chunks)
    output = tmp_path / "labeled.csv"
    counts = label.write_labeled_data(output, chunksize=2)
    assert counts == {
        "source_rows": 4, "chunks_read": 3, "coupon_samples": 3, "excluded_rows": 1,
        "positive": 1, "negative": 2, "no_consumption": 1, "late_consumption": 1,
    }
    result = pd.read_csv(output)
    assert result.columns.tolist() == label.LABEL_COLUMNS
    assert result["label"].tolist() == [1, 0, 0]
    assert output.read_text(encoding="utf-8").count("user_id,") == 1
    assert "null" in output.read_text(encoding="utf-8")


def test_existing_output_is_preserved(tmp_path):
    output = tmp_path / "labeled.csv"
    output.write_text("existing result", encoding="utf-8")
    with pytest.raises(FileExistsError):
        label.write_labeled_data(output)
    assert output.read_text(encoding="utf-8") == "existing result"


def test_failure_does_not_leave_partial_output(tmp_path, monkeypatch):
    def simulated_chunks(**kwargs):
        yield make_records([(10, "20160425", None)])
        yield make_records([(10, "20160425", "20160424")])
    monkeypatch.setattr(label, "iter_offline_train", simulated_chunks)
    output = tmp_path / "labeled.csv"
    with pytest.raises(ValueError):
        label.write_labeled_data(output)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []
