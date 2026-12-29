# data/custom_template.py
# =============================================================================
# FILE MẪU DÀNH CHO THÀNH VIÊN THÊM DATASET MỚI (vd: junyi20, ednet_kt1, dbe_kt22...)
# =============================================================================
#
# Quy trình 3 bước cực gọn:
#   Bước 1: Đặt file CSV gốc vào thư mục:  datasets/raw/<ten_dataset>/
#   Bước 2: Copy hàm mẫu `load_my_dataset` bên dưới sang `data/loaders.py` và sửa tên cột
#           theo đúng file CSV bạn đang phụ trách.
#   Bước 3: Đăng ký tên dataset vào `AVAILABLE_DATASETS` & `load_dataset()` trong `data/registry.py`
#           (và khai báo cấu hình khối đặc trưng trong `config.py` nếu khác mặc định 5 khối).
#
# Sau khi xong 3 bước:
#   - Chạy kiểm tra phân bố các cột trước khi train:
#       python run_experiment.py --dataset <ten_dataset> --eda-only
#   - Chạy test nhanh 1 fold 2 epoch:
#       python run_experiment.py --dataset <ten_dataset> --quick
#   - Chạy chính thức 5 fold cho đủ 3 mô hình (edkt, dkt_plus, ag_edkt_plus):
#       python run_experiment.py --dataset <ten_dataset>

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .loaders import remap_id_column, subsample_users


def load_my_dataset(
    csv_path: Path,
    time_threshold: int = 400,
    max_users: Optional[int] = 5000,
    sample_seed: int = 42,
) -> Tuple[pd.DataFrame, int]:
    """Hàm mẫu chuẩn hóa 1 file CSV bất kỳ về đúng định dạng của AG-EDKT+.

    Yêu cầu đầu ra:
      - DataFrame có ít nhất 4 cột lõi: 'user_id', 'skill_id' (1..M), 'correct' (0/1), 'time' (giây).
      - Các cột hành vi giàu tùy bộ (vd: 'attempt_level', 'first_action', 'part', 'confidence'...)
        đều phải là số nguyên liên tục 0..K-1 (không chứa NaN hoặc số âm).
      - Trả về (df, skill_num) với skill_num = int(df['skill_id'].max()) + 1.
    """
    raw_df = pd.read_csv(csv_path, low_memory=False)
    raw_rows = len(raw_df)

    # 1. Đổi tên các cột gốc trong file CSV của bạn về tên chuẩn
    df = raw_df.rename(
        columns={
            "STUDENT_COL": "user_id",        # vd: 'uuid', 'Anon Student Id', 'user_id'
            "SKILL_COL": "skill_id",         # vd: 'ucid', 'KC(SubSkills)', 'tags'
            "CORRECT_COL": "correct",        # vd: 'is_correct', 'Correct First Attempt'
            "TIME_COL": "time",              # vd: 'total_sec_taken', 'elapsed_time', 'Step Duration (sec)'
            "ORDER_COL": "order_id",         # vd: 'timestamp', 'order_id' (để sắp xếp thời gian)
        }
    )

    # 2. Lọc bỏ dòng thiếu kỹ năng hoặc nhãn không hợp lệ
    df = df[df["skill_id"].notna()].copy()
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    df = df[df["correct"].isin([0, 1])].copy()
    df["correct"] = df["correct"].astype(np.int64)

    # 3. Chuẩn hóa thời gian về đơn vị GIÂY và cắt ngoại lai (tránh giá trị hàng chục nghìn giây)
    #    Lưu ý: Nếu cột gốc là mili-giây (như EdNet elapsed_time) thì nhớ chia 1000!
    df["time"] = pd.to_numeric(df["time"], errors="coerce").fillna(0.0).clip(0.0, float(time_threshold))

    # 4. Tạo các cột hành vi phân loại giàu có sẵn trong dataset (số nguyên 0..K-1)
    #    Ví dụ:
    #    att = pd.to_numeric(df["total_attempt_cnt"], errors="coerce").fillna(1).to_numpy()
    #    df["attempt_level"] = np.where(att <= 1, 0, np.where(att <= 3, 1, 2)).astype(np.int64)
    #    df["first_action"] = (pd.to_numeric(df["used_hint_cnt"], errors="coerce").fillna(0) > 0).astype(np.int64)

    # 5. Đánh lại mã user_id và skill_id liên tục (skill_id bắt đầu từ 1, dành 0 cho padding)
    df["user_id"] = remap_id_column(df["user_id"], start=1)
    df["skill_id"] = remap_id_column(df["skill_id"], start=1)

    # 6. Sắp xếp đúng thứ tự thời gian trong từng học sinh
    if "order_id" in df.columns:
        df = df.sort_values(["user_id", "order_id"], kind="mergesort").reset_index(drop=True)
    else:
        df = df.sort_values("user_id", kind="mergesort").reset_index(drop=True)

    # 7. Lấy mẫu cố định (vd 5,000 HS với seed=42) nếu dataset quá lớn
    df = subsample_users(df, max_users=max_users, min_records=3, seed=sample_seed)

    skill_num = int(df["skill_id"].max()) + 1
    df.attrs["raw_rows"] = raw_rows
    return df, skill_num
