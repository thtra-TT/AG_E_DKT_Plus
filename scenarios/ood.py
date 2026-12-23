# scenarios/ood.py
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from scenarios.traps import _clone_record

# ---------------------------------------------------------------------------
# 4. DỊCH CHUYỂN TỰ NHIÊN (NATURAL OOD) TRÊN ASSISTMENTS 2009 THẬT
# ---------------------------------------------------------------------------

def get_cross_school_folds(
    eligible_users: np.ndarray,
    user_school: Dict[int, int],
    n_splits: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """OOD 3A: Chia GroupKFold đảm bảo 0% trường học trùng nhau giữa Train và Test."""
    groups = np.array([user_school[int(u)] for u in eligible_users])
    gkf = GroupKFold(n_splits=n_splits)
    folds = []
    for tr_idx, te_idx in gkf.split(eligible_users, groups=groups):
        tr_schools = set(groups[tr_idx].tolist())
        te_schools = set(groups[te_idx].tolist())
        assert tr_schools.isdisjoint(te_schools), "Phát hiện rò rỉ trường học trong GroupKFold!"
        folds.append((eligible_users[tr_idx], eligible_users[te_idx]))
    return folds


def get_behavioral_shift_split(
    df: pd.DataFrame,
    eligible_users: np.ndarray,
    user_school: Dict[int, int],
    low_hint_thresh: float = 0.08,
    high_hint_thresh: float = 0.12,
) -> Tuple[np.ndarray, np.ndarray]:
    """OOD 3B: Train trên nhóm trường ít bấm gợi ý (first_action==1), Test trên nhóm hay bấm gợi ý."""
    sub_df = df[df["user_id"].isin(set(eligible_users.tolist()))]
    sc_fa1 = sub_df.groupby("school_id")["first_action"].apply(lambda s: float((s == 1).mean()))
    low_schools = set(sc_fa1[sc_fa1 < low_hint_thresh].index.tolist())
    high_schools = set(sc_fa1[sc_fa1 >= high_hint_thresh].index.tolist())
    train_u = np.array([u for u in eligible_users if user_school[int(u)] in low_schools])
    test_u = np.array([u for u in eligible_users if user_school[int(u)] in high_schools])
    return train_u, test_u


def _inject_real_school_tier(
    records: List[Dict[str, object]],
    user_school: Dict[int, int],
    school_tier_map: Dict[int, int],
    n_tiers: int = 4,
    mode: str = "id",
    seed: int = 42,
) -> List[Dict[str, object]]:
    rng = np.random.default_rng(seed)
    out: List[Dict[str, object]] = []
    for rec in records:
        new_rec = _clone_record(rec)
        seq_len = int(rec["length"])
        sid = user_school.get(int(rec["user_id"]), -1)
        if mode == "id":
            tier = int(school_tier_map.get(sid, n_tiers))
        elif mode == "shuffled":
            tier = int(rng.integers(0, n_tiers))
        elif mode == "unknown":
            tier = int(n_tiers)
        else:
            raise ValueError(f"mode không hợp lệ: {mode}")
        new_rec["blocks"]["school_tier"] = np.full(seq_len, tier, dtype=np.int64)
        out.append(new_rec)
    return out


def make_real_school_tier_splits(
    train_recs: List[Dict[str, object]],
    val_recs: List[Dict[str, object]],
    test_recs: List[Dict[str, object]],
    user_school: Dict[int, int],
    seed: int = 42,
):
    """OOD 3C: Phân 4 hạng trường (tứ phân vị tỷ lệ làm đúng) từ tập train làm cột 'school_tier' (dim 5).

    Slot 0..3 = 4 hạng trường đã biết; slot 4 = trường mới chưa xếp hạng ('unknown').
    """
    tr_school_accs: Dict[int, List[float]] = {}
    for rec in train_recs:
        sid = user_school[int(rec["user_id"])]
        tr_school_accs.setdefault(sid, []).append(float(np.mean(rec["target_correct"])))
    sc_mean = {sid: float(np.mean(v)) for sid, v in tr_school_accs.items()}
    edges = np.quantile(list(sc_mean.values()), [0.25, 0.50, 0.75])
    school_tier_map = {
        sid: min(3, max(0, int(np.searchsorted(edges, acc, side="right"))))
        for sid, acc in sc_mean.items()
    }

    tr = _inject_real_school_tier(train_recs, user_school, school_tier_map, n_tiers=4, mode="id", seed=seed)
    val_id = _inject_real_school_tier(val_recs, user_school, school_tier_map, n_tiers=4, mode="id", seed=seed + 10)
    val_sh = _inject_real_school_tier(val_recs, user_school, school_tier_map, n_tiers=4, mode="shuffled", seed=seed + 20)
    te_sh = _inject_real_school_tier(test_recs, user_school, school_tier_map, n_tiers=4, mode="shuffled", seed=seed + 30)
    te_unk = _inject_real_school_tier(test_recs, user_school, school_tier_map, n_tiers=4, mode="unknown", seed=seed + 40)
    return tr, val_id, val_sh, te_sh, te_unk
