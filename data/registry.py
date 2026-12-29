# data/registry.py
# Điểm kết nối trung tâm cho tất cả dataset của nhóm.
# Khi thành viên thêm 1 bộ dữ liệu mới (theo mẫu ở data/custom_template.py),
# chỉ cần đăng ký thêm 1 dòng vào hàm load_dataset() bên dưới là chạy được ngay toàn bộ pipeline.

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from config import Config
from .loaders import (
    compute_dataset_stats,
    load_assist09,
    load_assist17,
    load_oli2011,
)

# Danh sách dataset đã tích hợp sẵn loader trong dự án.
# Thành viên thêm bộ mới chỉ cần thêm tên vào tuple này và nhánh tương ứng ở load_dataset().
AVAILABLE_DATASETS: Tuple[str, ...] = (
    "assist09",
    "oli2011",
    "assist17",
)


@dataclass
class LoadedDataset:
    """Gói dữ liệu chuẩn hóa trả về cho bước vẽ EDA, chia fold và huấn luyện."""

    name: str
    df: pd.DataFrame
    skill_num: int
    feature_blocks: Tuple[str, ...]
    stats: Dict[str, object]
    user_school: Optional[Dict[int, int]] = None


def load_dataset(
    dataset: str,
    csv_path: Path,
    cfg: Config,
    include_school: bool = False,
) -> LoadedDataset:
    """Đọc dữ liệu theo tên dataset, tự động gom thống kê EDA và danh sách khối đặc trưng."""
    user_school: Optional[Dict[int, int]] = None

    if dataset == "assist09":
        if include_school:
            df, skill_num, user_school = load_assist09(
                csv_path,
                time_threshold=cfg.time_threshold,
                include_school=True,
                max_users=cfg.max_users,
                sample_seed=cfg.sample_seed,
            )
        else:
            df, skill_num = load_assist09(
                csv_path,
                time_threshold=cfg.time_threshold,
                include_school=False,
                max_users=cfg.max_users,
                sample_seed=cfg.sample_seed,
            )
    elif dataset == "oli2011":
        df, skill_num = load_oli2011(
            csv_path,
            time_cap=cfg.time_threshold,
            max_users=cfg.max_users,
            sample_seed=cfg.sample_seed,
        )
    elif dataset == "assist17":
        if include_school:
            df, skill_num, user_school = load_assist17(
                csv_path,
                time_threshold=cfg.time_threshold,
                include_school=True,
                max_users=cfg.max_users,
                sample_seed=cfg.sample_seed,
            )
        else:
            df, skill_num = load_assist17(
                csv_path,
                time_threshold=cfg.time_threshold,
                include_school=False,
                max_users=cfg.max_users,
                sample_seed=cfg.sample_seed,
            )
    else:
        raise ValueError(
            f"Dataset '{dataset}' chưa được đăng ký trong data/registry.py.\n"
            f"Các bộ hiện có: {AVAILABLE_DATASETS}.\n"
            f"Xem hướng dẫn thêm bộ mới trong README.md và mẫu data/custom_template.py."
        )

    # Giữ lại các khối đặc trưng cơ sở thực sự tồn tại trong DataFrame
    # (skill_correct, time_correct, time_level sẽ được tạo ở preprocessing.py từ skill_id, correct, time)
    derived_blocks = {"skill_correct", "time_correct", "time_level"}
    active_blocks = tuple(
        blk for blk in cfg.feature_blocks
        if blk in derived_blocks or blk in df.columns
    )

    raw_rows = int(df.attrs.get("raw_rows", len(df)))
    stats = compute_dataset_stats(
        df=df,
        raw_rows=raw_rows,
        skill_num=skill_num,
        feature_blocks=active_blocks,
        min_user_records=cfg.min_user_records,
    )
    return LoadedDataset(
        name=dataset,
        df=df,
        skill_num=skill_num,
        feature_blocks=active_blocks,
        stats=stats,
        user_school=user_school,
    )
