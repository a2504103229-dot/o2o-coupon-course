"""复现作者第一赛季的时间窗口，保存样本与线下历史记录。"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .config import DATA_FILES, PROJECT_ROOT
from .data_loader import (
    OFFLINE_TEST_COLUMNS,
    OFFLINE_TRAIN_COLUMNS,
    OFFLINE_TRAIN_DTYPES,
    iter_offline_test,
    iter_offline_train,
)
from .label import DEFAULT_OUTPUT as LABELED_INPUT
from .label import LABEL_COLUMNS


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"


@dataclass(frozen=True)
class TimeWindow:
    name: str
    role: str
    history_start: str
    history_end: str
    sample_start: str
    sample_end: str


WINDOWS = (
    TimeWindow("dataset1", "train", "20160101", "20160413", "20160414", "20160514"),
    TimeWindow("dataset2", "validation", "20160201", "20160514", "20160515", "20160615"),
    TimeWindow("dataset3", "test", "20160315", "20160630", "20160701", "20160731"),
)


def select_samples(records: pd.DataFrame, window: TimeWindow) -> pd.DataFrame:
    """按领券日期选取样本，包含起止两天，保留顺序与重复记录。"""

    mask = records["date_received"].between(window.sample_start, window.sample_end)
    return records.loc[mask.fillna(False)].copy()


def select_history(records: pd.DataFrame, window: TimeWindow) -> pd.DataFrame:
    """照搬作者的历史筛选逻辑，而不是只按领券日期筛选。

    有消费日期：消费日期落入历史窗口才入选。
    无消费日期：领券日期落入历史窗口才入选。
    普通消费也可以入选；不筛掉无券记录，不去重、不填补。
    """

    consumed_in_window = records["date"].between(window.history_start, window.history_end)
    received_in_window = records["date_received"].between(
        window.history_start, window.history_end
    )
    mask = consumed_in_window.fillna(False) | (
        records["date"].isna() & received_in_window.fillna(False)
    )
    return records.loc[mask].copy()


def _append_csv(frame: pd.DataFrame, destination) -> None:
    frame.to_csv(destination, index=False, header=False, na_rep="null")


def write_time_splits(
    labeled_path: Path = LABELED_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    chunksize: int = 100_000,
) -> list[dict]:
    """分块划分，全部成功后才发布整个目录；已有结果不覆盖。"""

    if isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")
    labeled_path, output_dir = Path(labeled_path), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; not overwritten: {output_dir}")
    for source in (labeled_path, DATA_FILES["offline_train"], DATA_FILES["offline_test"]):
        if not source.is_file():
            raise FileNotFoundError(f"Required input not found: {source}")

    stats = [{
        "dataset": w.name, "role": w.role,
        "history_start": w.history_start, "history_end": w.history_end,
        "sample_start": w.sample_start, "sample_end": w.sample_end,
        "sample_rows": 0, "positive": 0 if w.role != "test" else None,
        "negative": 0 if w.role != "test" else None,
        "positive_rate": None, "history_rows": 0,
    } for w in WINDOWS]

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".split-", dir=output_dir.parent) as temporary_dir:
        staged = Path(temporary_dir) / "splits"
        staged.mkdir()
        with ExitStack() as stack:
            files = {}
            for window in WINDOWS:
                for kind in ("samples", "history"):
                    destination = stack.enter_context(
                        (staged / f"{window.name}_{kind}.csv").open(
                            "w", encoding="utf-8", newline=""
                        )
                    )
                    if kind == "history":
                        columns = OFFLINE_TRAIN_COLUMNS
                    else:
                        columns = OFFLINE_TEST_COLUMNS if window.role == "test" else LABEL_COLUMNS
                    pd.DataFrame(columns=columns).to_csv(destination, index=False)
                    files[window.name, kind] = destination

            # 训练/验证样本从已核验的标签表选取，沿用现有 label。
            with pd.read_csv(
                labeled_path, dtype={**OFFLINE_TRAIN_DTYPES, "label": "Int8"},
                na_values=["null"], keep_default_na=True, chunksize=chunksize,
            ) as reader:
                for records in reader:
                    if list(records.columns) != LABEL_COLUMNS:
                        raise ValueError("Labeled CSV columns do not match the expected schema.")
                    if records[["coupon_id", "date_received", "label"]].isna().any().any():
                        raise ValueError("Labeled CSV has a missing coupon ID, receipt date or label.")
                    if not records["label"].isin([0, 1]).all():
                        raise ValueError("Labeled CSV labels must be 0 or 1.")
                    for i, window in enumerate(WINDOWS[:2]):
                        samples = select_samples(records, window)
                        positive = int(samples["label"].sum())
                        stats[i]["sample_rows"] += len(samples)
                        stats[i]["positive"] += positive
                        stats[i]["negative"] += len(samples) - positive
                        _append_csv(samples, files[window.name, "samples"])
                        del samples
                    del records

            # 一次扫描原始线下训练表，同时提取三个历史窗口。
            with closing(iter_offline_train(chunksize=chunksize)) as chunks:
                for records in chunks:
                    for i, window in enumerate(WINDOWS):
                        history = select_history(records, window)
                        stats[i]["history_rows"] += len(history)
                        _append_csv(history, files[window.name, "history"])
                        del history
                    del records

            # 作者的 dataset3 就是官方测试表，不生成消费日期或标签。
            with closing(iter_offline_test(chunksize=chunksize)) as chunks:
                for records in chunks:
                    samples = select_samples(records, WINDOWS[2])
                    if len(samples) != len(records):
                        raise ValueError("Test CSV contains receipts outside July 2016.")
                    stats[2]["sample_rows"] += len(samples)
                    _append_csv(samples, files[WINDOWS[2].name, "samples"])
                    del records, samples

        for stat in stats[:2]:
            if stat["sample_rows"]:
                stat["positive_rate"] = stat["positive"] / stat["sample_rows"]
        pd.DataFrame(stats).to_csv(staged / "summary.csv", index=False, na_rep="null")
        # Windows rename refuses to overwrite a directory created meanwhile.
        staged.rename(output_dir)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the author's season-one time windows.")
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    if args.chunksize <= 0:
        parser.error("--chunksize must be a positive integer")
    try:
        stats = write_time_splits(chunksize=args.chunksize)
    except (FileExistsError, FileNotFoundError) as error:
        parser.error(str(error))
    for stat in stats:
        print(f"[{stat['dataset']}: {stat['role']}]")
        print(f"sample_rows: {stat['sample_rows']}")
        if stat["positive"] is not None:
            print(f"positive: {stat['positive']}")
            print(f"negative: {stat['negative']}")
            rate = stat["positive_rate"]
            print(f"positive_rate: {rate:.2%}" if rate is not None else "positive_rate: null")
        print(f"history_rows: {stat['history_rows']}")
    print(f"output_dir: {DEFAULT_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
