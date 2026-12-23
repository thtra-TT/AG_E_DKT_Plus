# data/loaders.py
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. ĐỌC VÀ LÀM SẠCH 2 BỘ DỮ LIỆU GỐC
# ---------------------------------------------------------------------------

def load_assist09(
    csv_path: Path,
    time_threshold: int = 400,
    include_school: bool = False,
):
    """Đọc và làm sạch ASSISTments 2009 (chrono-dedup, sửa lỗi tràn skill_id >= 124).

    Kết quả chuẩn với >= 3 dòng/học sinh: 3,835 học sinh, skill_num = 124 (chỉ số 1..123).
    """
    df = pd.read_csv(csv_path, encoding="latin-1", on_bad_lines="skip", low_memory=False)
    df = df.rename(
        columns={
            "ms_first_response": "time",
            "hint_count": "_hint_count",
            "hint_total": "hint_count",
        }
    )
    # Các dòng thiếu skill_id không hợp lệ cho bài toán theo dõi kỹ năng
    df = df[df["skill_id"].notna()].copy()

    keep_cols = [
        "order_id",
        "skill_id",
        "user_id",
        "original",
        "correct",
        "attempt_count",
        "time",
        "hint_count",
        "problem_id",
        "first_action",
        "template_id",
        "opportunity",
    ]
    if include_school:
        keep_cols.append("school_id")

    df = df[keep_cols].fillna(0)
    df = df[df["original"] == 1]
    df = df[df["correct"].isin([0, 1])].copy()

    # Đổi ms -> giây nguyên, lọc thời gian hợp lệ (0, time_threshold]
    df["time"] = (pd.to_numeric(df["time"], errors="coerce").fillna(0) // 1000).astype(np.int64)
    df = df[(df["time"] > 0) & (df["time"] <= time_threshold)].copy()

    int_cols = ["order_id", "skill_id", "user_id", "correct", "attempt_count", "first_action"]
    if include_school:
        int_cols.append("school_id")
    for col in int_cols:
        df[col] = df[col].astype(np.int64)

    # Sửa lỗi bản gốc 2017: remap skill_id rời rạc (1..378) về liên tục (1..123)
    unique_skills = sorted(df["skill_id"].unique().tolist())
    skill_map = {raw_id: idx + 1 for idx, raw_id in enumerate(unique_skills)}
    df["skill_id"] = df["skill_id"].map(skill_map).astype(np.int64)

    # Sắp xếp theo thời gian (user_id, order_id) và khử dòng trùng
    df = df.sort_values(["user_id", "order_id"], kind="mergesort").reset_index(drop=True)
    df = df.drop_duplicates(subset=["user_id", "order_id"], keep="first").reset_index(drop=True)

    skill_num = int(df["skill_id"].max()) + 1
    if include_school:
        # Gán mỗi học sinh về trường học xuất hiện nhiều nhất (mode)
        user_school = (
            df.groupby("user_id")["school_id"]
            .agg(lambda s: int(s.mode().iloc[0]))
            .to_dict()
        )
        return df, skill_num, user_school
    return df, skill_num


def load_oli2011(csv_path: Path, time_cap: int = 150) -> Tuple[pd.DataFrame, int]:
    """Đọc và làm sạch OLI Statics F2011 (bỏ dòng thiếu KC: validkc).

    Kết quả chuẩn với >= 3 dòng/học sinh: 331 học sinh, 80 kỹ năng thực (chỉ số 1..80 -> skill_num = 81).
    """
    df = pd.read_csv(csv_path, low_memory=False)
    df = df.rename(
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
    # Sửa lỗi bản gốc 2017: loại bỏ cả -1 (int) lẫn "-1" (str)
    df = df[(df["skill_id"] != -1) & (df["skill_id"] != "-1")].copy()

    df["correct"] = df["correct"].map({"CORRECT": 1, "INCORRECT": 0}).astype(np.int64)
    times = pd.to_numeric(df["time"], errors="coerce").fillna(0).astype(np.int64)
    df["time"] = np.minimum(times, time_cap)

    skill_vals = sorted(df["skill_id"].astype(str).unique().tolist())
    df["skill_id"] = df["skill_id"].astype(str).map({v: i + 1 for i, v in enumerate(skill_vals)}).astype(np.int64)

    user_vals = sorted(df["user_id"].astype(str).unique().tolist())
    df["user_id"] = df["user_id"].astype(str).map({v: i + 1 for i, v in enumerate(user_vals)}).astype(np.int64)

    action_vals = sorted(df["first_action"].astype(str).unique().tolist())
    df["first_action"] = df["first_action"].astype(str).map({v: i for i, v in enumerate(action_vals)}).astype(np.int64)

    # Rời rạc số lần thử theo chuẩn OLI: ==1 -> 0, (1,5] -> 1, >5 -> 2, khác -> 3
    attempts = pd.to_numeric(df["attempt_count"], errors="coerce").fillna(-1).to_numpy()
    df["attempt_level"] = np.where(
        attempts == 1, 0, np.where((attempts > 1) & (attempts <= 5), 1, np.where(attempts > 5, 2, 3))
    ).astype(np.int64)

    df = df.sort_values("user_id", kind="mergesort").reset_index(drop=True)
    skill_num = int(df["skill_id"].max()) + 1
    return df, skill_num

