"""保存数据目录并检查三个CSV文件是否存在"""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The environment variable keeps the project portable.  The default is the
# local reference-repository path supplied for this course project.
DEFAULT_DATA_DIR = Path(r"D:\O2O-Coupon-Usage-Forecast-master\O2O_data")
DATA_DIR = Path(os.environ.get("O2O_DATA_DIR", DEFAULT_DATA_DIR)).expanduser()

DATA_FILES = {
    "offline_train": DATA_DIR / "ccf_offline_stage1_train.csv",
    "online_train": DATA_DIR / "ccf_online_stage1_train.csv",
    "offline_test": DATA_DIR / "ccf_offline_stage1_test_revised.csv",
}


def validate_data_files() -> dict[str, Path]:
    """Return configured files after checking that all three exist."""

    missing = [path for path in DATA_FILES.values() if not path.is_file()]
    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(
            "The required O2O data files were not found:\n"
            f"{formatted}\n"
            "Set O2O_DATA_DIR to the directory containing the three CSV files."
        )
    return DATA_FILES.copy()
