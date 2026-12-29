# data/preprocessing.py
# Chuẩn hóa thời gian (fit riêng trên tập train của từng fold -> 0% rò rỉ dữ liệu),
# tạo 2 khối đặc trưng chéo của E-DKT (skill_correct, time_correct) và chuyển thành chuỗi học sinh.

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import Config


class TimePreprocessor:
    """Chuẩn hóa z-score thời gian theo từng skill_id (chỉ fit trên train fold) và chia 4 mức."""

    def __init__(self, boundaries: Tuple[float, float, float] = (-0.8, -0.6, 0.0)):
        self.boundaries = boundaries
        self.mean_map: Dict[int, float] = {}
        self.std_map: Dict[int, float] = {}
        self.global_mean: float = 0.0
        self.global_std: float = 1.0
        self._fitted = False

    def fit(self, train_df: pd.DataFrame) -> "TimePreprocessor":
        stats = train_df.groupby("skill_id")["time"].agg(["mean", lambda s: s.std(ddof=0)])
        stats.columns = ["mean", "std"]
        self.mean_map = stats["mean"].to_dict()
        self.std_map = stats["std"].fillna(0.0).to_dict()
        self.global_mean = float(train_df["time"].mean())
        g_std = float(train_df["time"].std(ddof=0))
        self.global_std = g_std if g_std > 0 else 1.0
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Cần gọi fit(train_df) trước khi gọi transform().")
        out = df.copy()
        means = out["skill_id"].map(self.mean_map).fillna(self.global_mean).to_numpy(dtype=np.float64)
        stds = out["skill_id"].map(self.std_map).fillna(self.global_std).to_numpy(dtype=np.float64)
        times = out["time"].to_numpy(dtype=np.float64)

        z = np.zeros_like(times, dtype=np.float64)
        valid = stds > 0.0
        z[valid] = (times[valid] - means[valid]) / stds[valid]

        # Chia 4 mức thời gian: <=b0 -> 0, (b0,b1] -> 1, (b1,b2] -> 2, >b2 -> 3
        out["time_level"] = np.searchsorted(self.boundaries, z, side="left").astype(np.int64)

        # Chỉ tự rời rạc attempt_count nếu loader chưa tạo sẵn cột attempt_level
        if "attempt_level" not in out.columns and "attempt_count" in out.columns:
            att = pd.to_numeric(out["attempt_count"], errors="coerce").fillna(0).to_numpy()
            out["attempt_level"] = np.where(att == 0, 0, np.where(att == 1, 1, 2)).astype(np.int64)
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df)


def add_cross_features(
    df: pd.DataFrame,
    skill_num: int,
    feature_blocks: Sequence[str],
    time_num: int = 4,
    extra_blocks: Optional[Dict[str, int]] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Tạo 2 khối chéo E-DKT (skill_correct, time_correct) và tự động tính kích thước mọi khối."""
    out = df.copy()
    skill = out["skill_id"].to_numpy(dtype=np.int64)
    correct = out["correct"].to_numpy(dtype=np.int64)
    time_lvl = out["time_level"].to_numpy(dtype=np.int64)

    out["skill_correct"] = skill + correct * skill_num
    out["time_correct"] = time_lvl + correct * time_num

    block_dims: Dict[str, int] = {
        "skill_id": skill_num,
        "correct": 2,
        "time_level": time_num,
        "skill_correct": skill_num * 2,
        "time_correct": time_num * 2,
    }

    # Tự nhận kích thước cho mọi khối phân loại có trong dữ liệu (first_action, attempt_level, part, confidence...)
    for blk in feature_blocks:
        if blk not in block_dims and blk in out.columns:
            col_max = int(pd.to_numeric(out[blk], errors="coerce").fillna(0).max())
            block_dims[blk] = max(2, col_max + 1)

    if extra_blocks:
        block_dims.update(extra_blocks)
    return out, block_dims


def build_student_records(
    df: pd.DataFrame,
    feature_blocks: Sequence[str],
    min_user_records: int = 3,
    max_seq_len: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Dịch chuỗi mỗi học sinh 1 bước để tạo cặp (đầu vào bước t -> nhãn cần đoán bước t+1)."""
    records: List[Dict[str, object]] = []
    for user_id, group in df.groupby("user_id", sort=False):
        n = len(group)
        if n < min_user_records:
            continue
        limit = min(n - 1, max_seq_len) if max_seq_len is not None else (n - 1)
        blocks = {
            name: group[name].to_numpy(dtype=np.int64)[:-1][:limit]
            for name in feature_blocks
        }
        records.append(
            {
                "user_id": int(user_id),
                "length": limit,
                "blocks": blocks,
                "prev_skill": group["skill_id"].to_numpy(dtype=np.int64)[:-1][:limit],
                "target_skill": group["skill_id"].to_numpy(dtype=np.int64)[1 : 1 + limit],
                "target_correct": group["correct"].to_numpy(dtype=np.float32)[1 : 1 + limit],
            }
        )
    return records


def prepare_fold_data(
    raw_df: pd.DataFrame,
    train_users: np.ndarray,
    val_users: Optional[np.ndarray],
    test_users: np.ndarray,
    cfg: Config,
    skill_num: int,
):
    """Chuẩn bị (train_recs, val_recs, test_recs, block_dims) cho 1 fold (đảm bảo 0% rò rỉ dữ liệu)."""
    train_df = raw_df[raw_df["user_id"].isin(train_users)].copy()
    test_df = raw_df[raw_df["user_id"].isin(test_users)].copy()
    val_df = (
        raw_df[raw_df["user_id"].isin(val_users)].copy()
        if val_users is not None and len(val_users) > 0
        else None
    )

    # Fit TimePreprocessor chỉ trên train_df rồi mới áp sang val/test
    tp = TimePreprocessor(boundaries=cfg.time_boundaries)
    train_df = tp.fit_transform(train_df)
    test_df = tp.transform(test_df)
    if val_df is not None:
        val_df = tp.transform(val_df)

    train_df, block_dims = add_cross_features(
        train_df, skill_num=skill_num, feature_blocks=cfg.feature_blocks, extra_blocks=cfg.extra_blocks
    )
    # Bảo đảm kích thước các cột phân loại phủ hết giá trị ở val/test (không copy lại toàn bộ raw_df)
    for blk in cfg.feature_blocks:
        if blk not in ("skill_id", "correct", "time_level", "skill_correct", "time_correct") and blk in raw_df.columns:
            col_max = int(pd.to_numeric(raw_df[blk], errors="coerce").fillna(0).max())
            block_dims[blk] = max(block_dims.get(blk, 2), col_max + 1)

    test_df, _ = add_cross_features(
        test_df, skill_num=skill_num, feature_blocks=cfg.feature_blocks, extra_blocks=cfg.extra_blocks
    )
    if val_df is not None:
        val_df, _ = add_cross_features(
            val_df, skill_num=skill_num, feature_blocks=cfg.feature_blocks, extra_blocks=cfg.extra_blocks
        )

    base_blocks = [b for b in cfg.feature_blocks if b in train_df.columns]
    train_recs = build_student_records(train_df, base_blocks, cfg.min_user_records, cfg.max_seq_len)
    test_recs = build_student_records(test_df, base_blocks, cfg.min_user_records, cfg.max_seq_len)
    val_recs = (
        build_student_records(val_df, base_blocks, cfg.min_user_records, cfg.max_seq_len)
        if val_df is not None
        else None
    )
    return train_recs, val_recs, test_recs, block_dims
