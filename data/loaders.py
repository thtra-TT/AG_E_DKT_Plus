# data/loaders.py
# Chứa các hàm đọc và làm sạch dữ liệu gốc về 1 bảng chuẩn chung cho E-DKT / AG-EDKT+.
#
# Chuẩn đầu ra (DataFrame) của mọi hàm load_*:
#   - Bắt buộc có: user_id (int), skill_id (int, 1..M), correct (0/1), time (số dương/không âm theo giây).
#   - Tùy chọn các khối hành vi phân loại (đã rời rạc thành số nguyên 0..K-1):
#       first_action, attempt_level, hoặc tên bất kỳ (part, confidence, difficulty, options...).
#   - Mỗi học sinh đã được sắp xếp đúng thứ tự thời gian.

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# TIỆN ÍCH DÙNG CHUNG CHO MỌI DATASET (kể cả các bộ thành viên tự thêm sau)
# ---------------------------------------------------------------------------

def subsample_users(
    df: pd.DataFrame,
    max_users: Optional[int],
    min_records: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Lấy mẫu cố định tối đa `max_users` học sinh (trong nhóm có >= min_records dòng).

    Giúp cả nhóm thống nhất cách lấy mẫu (mặc định 5,000 HS, seed=42 theo chuẩn pyKT)
    đối với các bộ dữ liệu triệu dòng như ASSIST12, Junyi 2020, EdNet-KT1, XES3G5M...
    """
    if max_users is None or max_users <= 0:
        return df
    counts = df.groupby("user_id").size()
    eligible = np.sort(counts[counts >= min_records].index.to_numpy())
    if len(eligible) <= max_users:
        return df
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(eligible, size=int(max_users), replace=False).tolist())
    return df[df["user_id"].isin(chosen)].reset_index(drop=True)


def remap_id_column(series: pd.Series, start: int = 1) -> pd.Series:
    """Đánh lại mã số liên tục (start, start+1, ...) cho cột ID rời rạc hoặc dạng chuỗi."""
    vals = sorted(series.astype(str).unique().tolist())
    mapping = {v: idx + start for idx, v in enumerate(vals)}
    return series.astype(str).map(mapping).astype(np.int64)


def compute_dataset_stats(
    df: pd.DataFrame,
    raw_rows: int,
    skill_num: int,
    feature_blocks: Sequence[str],
    min_user_records: int = 3,
) -> Dict[str, object]:
    """Tổng hợp thống kê sạch của bộ dữ liệu để vẽ biểu đồ EDA và xuất bảng Dataset_Info."""
    counts = df.groupby("user_id").size()
    eligible_users = counts[counts >= min_user_records]
    elig_df = df[df["user_id"].isin(eligible_users.index)]
    seq_lens = eligible_users.to_numpy(dtype=np.int64)

    # Xác định các cột hành vi phân loại hiện có (ngoài 4 cột lõi user/skill/correct/time)
    base_ignore = {
        "user_id", "skill_id", "correct", "time", "order_id", "action_num",
        "original", "problem_id", "template_id", "opportunity", "school_id",
        "attempt_count", "hint_count",
    }
    extra_cat_cols = [c for c in df.columns if c not in base_ignore]

    return {
        "raw_rows": int(raw_rows),
        "filtered_rows": int(len(df)),
        "eligible_users": int(len(eligible_users)),
        "eligible_rows": int(len(elig_df)),
        "skill_num": int(skill_num),
        "real_skills": int(df["skill_id"].nunique()),
        "positive_rate": float(elig_df["correct"].mean()) if len(elig_df) > 0 else 0.0,
        "seq_len_min": int(seq_lens.min()) if len(seq_lens) else 0,
        "seq_len_median": float(np.median(seq_lens)) if len(seq_lens) else 0.0,
        "seq_len_mean": float(np.mean(seq_lens)) if len(seq_lens) else 0.0,
        "seq_len_p95": float(np.percentile(seq_lens, 95)) if len(seq_lens) else 0.0,
        "seq_len_max": int(seq_lens.max()) if len(seq_lens) else 0,
        "feature_blocks": list(feature_blocks),
        "behavioral_cols": extra_cat_cols,
    }


# ---------------------------------------------------------------------------
# 1. ASSISTments 2009-2010 (đã sửa lỗi tràn skill_id >= 124 của bản gốc 2017)
# ---------------------------------------------------------------------------

def load_assist09(
    csv_path: Path,
    time_threshold: int = 400,
    include_school: bool = False,
    max_users: Optional[int] = None,
    sample_seed: int = 42,
):
    """Đọc và làm sạch ASSISTments 2009 (chrono-dedup).

    Kết quả chuẩn (>= 3 dòng/HS): 3,835 học sinh, 124 kỹ năng (skill_num=124), 255,562 tương tác.
    """
    raw_df = pd.read_csv(csv_path, encoding="latin-1", on_bad_lines="skip", low_memory=False)
    raw_rows = len(raw_df)
    df = raw_df.rename(
        columns={
            "ms_first_response": "time",
            "hint_count": "_hint_count",
            "hint_total": "hint_count",
        }
    )
    df = df[df["skill_id"].notna()].copy()

    keep_cols = [
        "order_id", "skill_id", "user_id", "original", "correct",
        "attempt_count", "time", "hint_count", "problem_id",
        "first_action", "template_id", "opportunity",
    ]
    if include_school and "school_id" in df.columns:
        keep_cols.append("school_id")

    df = df[keep_cols].fillna(0)
    df = df[df["original"] == 1]
    df = df[df["correct"].isin([0, 1])].copy()

    # Đổi mili-giây sang giây nguyên và lọc thời gian hợp lệ (0, time_threshold]
    df["time"] = (pd.to_numeric(df["time"], errors="coerce").fillna(0) // 1000).astype(np.int64)
    df = df[(df["time"] > 0) & (df["time"] <= time_threshold)].copy()

    int_cols = ["order_id", "skill_id", "user_id", "correct", "attempt_count", "first_action"]
    if include_school and "school_id" in df.columns:
        int_cols.append("school_id")
    for col in int_cols:
        df[col] = df[col].astype(np.int64)

    # Sửa lỗi bản gốc 2017: đánh lại mã kỹ năng rời rạc (1..378) về liên tục (1..123)
    unique_skills = sorted(df["skill_id"].unique().tolist())
    skill_map = {raw_id: idx + 1 for idx, raw_id in enumerate(unique_skills)}
    df["skill_id"] = df["skill_id"].map(skill_map).astype(np.int64)

    # Sắp xếp đúng thứ tự thời gian và bỏ dòng trùng order_id
    df = df.sort_values(["user_id", "order_id"], kind="mergesort").reset_index(drop=True)
    df = df.drop_duplicates(subset=["user_id", "order_id"], keep="first").reset_index(drop=True)

    # Rời rạc số lần thử thành 3 mức (0, 1, 2) khớp chuẩn E-DKT trên ASSIST09
    att = df["attempt_count"].to_numpy()
    df["attempt_level"] = np.where(att == 0, 0, np.where(att == 1, 1, 2)).astype(np.int64)

    df = subsample_users(df, max_users=max_users, seed=sample_seed)
    skill_num = int(df["skill_id"].max()) + 1

    # Đính kèm raw_rows vào attrs để tầng registry vẽ biểu đồ phễu lọc
    df.attrs["raw_rows"] = raw_rows

    if include_school and "school_id" in df.columns:
        user_school = (
            df.groupby("user_id")["school_id"]
            .agg(lambda s: int(s.mode().iloc[0]))
            .to_dict()
        )
        return df, skill_num, user_school
    return df, skill_num


# ---------------------------------------------------------------------------
# 2. OLI Statics F2011 (bản validkc đã sửa lỗi lọc thiếu KC "-1" / -1)
# ---------------------------------------------------------------------------

def load_oli2011(
    csv_path: Path,
    time_cap: int = 150,
    max_users: Optional[int] = None,
    sample_seed: int = 42,
) -> Tuple[pd.DataFrame, int]:
    """Đọc và làm sạch OLI Statics F2011 (bỏ các dòng thiếu KC).

    Kết quả chuẩn (>= 3 dòng/HS): 331 học sinh, 80 kỹ năng thực (skill_num=81), 137,954 tương tác.
    """
    raw_df = pd.read_csv(csv_path, low_memory=False)
    raw_rows = len(raw_df)
    df = raw_df.rename(
        columns={
            "Duration (sec)": "time",
            "Outcome": "correct",
            "KC (F2011)": "skill_id",
            "Anon Student Id": "user_id",
            "Student Response Type": "first_action",
            "Attempt At Step": "attempt_count",
        }
    )
    keep_cols = ["user_id", "skill_id", "correct", "time", "first_action", "attempt_count"]
    df = df[keep_cols].fillna(-1).copy()

    df = df[df["correct"].isin(["CORRECT", "INCORRECT"])]
    df = df[(df["time"] != ".") & (df["time"] != -1)]
    # Sửa lỗi bản 2017: lọc cả -1 dạng số lẫn "-1" dạng chuỗi
    df = df[(df["skill_id"] != -1) & (df["skill_id"] != "-1")].copy()

    df["correct"] = df["correct"].map({"CORRECT": 1, "INCORRECT": 0}).astype(np.int64)
    times = pd.to_numeric(df["time"], errors="coerce").fillna(0).astype(np.int64)
    df["time"] = np.minimum(times, time_cap)

    df["skill_id"] = remap_id_column(df["skill_id"], start=1)
    df["user_id"] = remap_id_column(df["user_id"], start=1)
    df["first_action"] = remap_id_column(df["first_action"], start=0)

    # Rời rạc số lần thử theo chuẩn OLI: ==1 -> 0, (1,5] -> 1, >5 -> 2, khác -> 3
    attempts = pd.to_numeric(df["attempt_count"], errors="coerce").fillna(-1).to_numpy()
    df["attempt_level"] = np.where(
        attempts == 1, 0, np.where((attempts > 1) & (attempts <= 5), 1, np.where(attempts > 5, 2, 3))
    ).astype(np.int64)

    df = df.sort_values("user_id", kind="mergesort").reset_index(drop=True)
    df = subsample_users(df, max_users=max_users, seed=sample_seed)
    skill_num = int(df["skill_id"].max()) + 1
    df.attrs["raw_rows"] = raw_rows
    return df, skill_num


# ---------------------------------------------------------------------------
# 3. ASSISTments 2017 (đã kiểm tra đúng tên cột trên file CSV gốc)
# ---------------------------------------------------------------------------

def load_assist17(
    csv_path: Path,
    time_threshold: int = 400,
    include_school: bool = False,
    max_users: Optional[int] = None,
    sample_seed: int = 42,
):
    """Đọc và làm sạch ASSISTments 2017 (anonymized_full_release_competition_dataset.csv).

    Giữ toàn bộ tương tác có nhãn 0/1 (giống giao thức pyKT: ~1,709 HS, 102 kỹ năng, ~942K dòng).
    Các cột hành vi ánh xạ chuẩn vào 5 khối E-DKT:
      - skill_id      <- 'skill' (102 kỹ năng -> 1..102)
      - time          <- 'timeTaken' (giây, cắt trần về [0, time_threshold])
      - first_action  <- tổ hợp 'frIsHelpRequest' và 'hint' (0=tự làm, 1=bấm gợi ý đầu, 2=dùng gợi ý sau)
      - attempt_level <- 'attemptCount' rời rạc 3 mức (<=1 -> 0, 2..3 -> 1, >=4 -> 2)
    """
    usecols = [
        "studentId", "action_num", "skill", "correct",
        "timeTaken", "attemptCount", "frIsHelpRequest", "hint",
    ]
    if include_school:
        usecols.append("MiddleSchoolId")

    raw_df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    raw_rows = len(raw_df)

    df = raw_df.rename(
        columns={
            "studentId": "user_id",
            "skill": "skill_id",
            "timeTaken": "time",
            "attemptCount": "attempt_count",
            "MiddleSchoolId": "school_id",
        }
    )
    df = df[df["skill_id"].notna()].copy()
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    df = df[df["correct"].isin([0, 1])].copy()
    df["correct"] = df["correct"].astype(np.int64)

    # Thời gian làm bài (giây), giới hạn trần để tránh outlier 9999s làm lệch z-score
    df["time"] = pd.to_numeric(df["time"], errors="coerce").fillna(0.0).clip(0.0, float(time_threshold))
    df["action_num"] = pd.to_numeric(df["action_num"], errors="coerce").fillna(0).astype(np.int64)
    df["user_id"] = pd.to_numeric(df["user_id"], errors="coerce").fillna(0).astype(np.int64)

    # Hành động ban đầu: 0 = tự làm không gợi ý, 1 = hỏi gợi ý ngay từ đầu, 2 = dùng gợi ý sau đó
    fr_help = pd.to_numeric(df["frIsHelpRequest"], errors="coerce").fillna(0).astype(np.int64).to_numpy()
    used_hint = pd.to_numeric(df["hint"], errors="coerce").fillna(0).astype(np.int64).to_numpy()
    df["first_action"] = np.where(fr_help == 1, 1, np.where(used_hint == 1, 2, 0)).astype(np.int64)

    # Số lần thử rời rạc 3 mức gọn gàng
    att = pd.to_numeric(df["attempt_count"], errors="coerce").fillna(1).to_numpy()
    df["attempt_level"] = np.where(att <= 1, 0, np.where(att <= 3, 1, 2)).astype(np.int64)

    # Đánh lại mã kỹ năng từ chuỗi tên kỹ năng sang 1..M và sắp xếp đúng thứ tự thời gian
    df["skill_id"] = remap_id_column(df["skill_id"], start=1)
    df = df.sort_values(["user_id", "action_num"], kind="mergesort").reset_index(drop=True)
    df = subsample_users(df, max_users=max_users, seed=sample_seed)
    skill_num = int(df["skill_id"].max()) + 1
    df.attrs["raw_rows"] = raw_rows

    if include_school and "school_id" in df.columns:
        df["school_id"] = pd.to_numeric(df["school_id"], errors="coerce").fillna(-1).astype(np.int64)
        user_school = (
            df.groupby("user_id")["school_id"]
            .agg(lambda s: int(s.mode().iloc[0]))
            .to_dict()
        )
        return df, skill_num, user_school
    return df, skill_num
