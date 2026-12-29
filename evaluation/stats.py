# evaluation/stats.py
# Kiểm định thống kê ghép cặp theo từng fold (paired t-test + hiệu chỉnh Holm-Bonferroni + Cohen's dz).
# Xuất kết quả khớp trực tiếp với các cột trong sheet Statistical_test của bảng Excel nhóm.

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


def holm_bonferroni(p_values: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Hiệu chỉnh Holm-Bonferroni cho nhiều phép kiểm định cùng lúc (bỏ qua giá trị None/NaN)."""
    valid_idx = [
        i for i, p in enumerate(p_values)
        if p is not None and math.isfinite(float(p))
    ]
    out: List[Optional[float]] = [None] * len(p_values)
    m = len(valid_idx)
    if m == 0:
        return out

    order = sorted(valid_idx, key=lambda i: float(p_values[i]))
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, adj)
        out[idx] = float(running_max)
    return out


def _paired_metric_test(
    runs_a: List[Dict[str, object]],
    runs_b: List[Dict[str, object]],
    metric_key: str,
) -> Dict[str, Optional[float]]:
    """Ghép cặp theo đúng (seed, fold) và tính mean diff (A - B), t-stat, p_raw, Cohen's dz."""
    map_a = {(r["seed"], r["fold"]): r.get(metric_key) for r in runs_a}
    map_b = {(r["seed"], r["fold"]): r.get(metric_key) for r in runs_b}
    common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))

    diffs = []
    for k in common_keys:
        va, vb = map_a[k], map_b[k]
        if va is not None and vb is not None and math.isfinite(float(va)) and math.isfinite(float(vb)):
            diffs.append(float(va) - float(vb))

    n = len(diffs)
    if n == 0:
        return {"n_pairs": 0, "delta_mean": None, "delta_std": None, "t_stat": None, "p_raw": None, "cohen_dz": None}

    arr = np.asarray(diffs, dtype=np.float64)
    mean_d = float(arr.mean())
    if n < 2:
        return {"n_pairs": n, "delta_mean": mean_d, "delta_std": 0.0, "t_stat": None, "p_raw": None, "cohen_dz": None}

    std_d = float(arr.std(ddof=1))
    if std_d == 0.0:
        p_val = 1.0 if mean_d == 0.0 else 0.0
        t_val = 0.0 if mean_d == 0.0 else None
        dz = 0.0
    else:
        res = stats.ttest_1samp(arr, 0.0)
        t_val = float(res.statistic) if math.isfinite(float(res.statistic)) else None
        p_val = float(res.pvalue) if math.isfinite(float(res.pvalue)) else None
        dz = float(mean_d / std_d)

    return {
        "n_pairs": n,
        "delta_mean": mean_d,
        "delta_std": std_d,
        "t_stat": t_val,
        "p_raw": p_val,
        "cohen_dz": dz,
    }


def _verdict_text(delta: Optional[float], p_holm: Optional[float], higher_is_better: bool) -> str:
    if delta is None:
        return "Insufficient data"
    if p_holm is None:
        return "Requires >= 2 folds"
    if p_holm >= 0.05:
        return "Equivalent (p_holm >= 0.05)"
    improved = (delta > 0) if higher_is_better else (delta < 0)
    return "Significantly better (p < 0.05)" if improved else "Significantly worse (p < 0.05)"


def compute_all_paired_tests(
    all_results: Dict[str, List[Dict[str, object]]],
    target_model: str = "ag_edkt_plus",
) -> List[Dict[str, object]]:
    """Chạy kiểm định ghép cặp cho target_model so với từng baseline có trong kết quả."""
    if target_model not in all_results or not all_results[target_model]:
        return []

    target_runs = all_results[target_model]
    metric_specs: Tuple[Tuple[str, str, bool], ...] = (
        ("test_auc", "AUC(N)", True),
        ("mono_viol", "mono_viol", False),
        ("test_r2", "R²", True),
        ("shap_h", "SHAP_H", True),
    )

    raw_rows: List[Dict[str, object]] = []
    for base_name, base_runs in all_results.items():
        if base_name == target_model or not base_runs:
            continue
        for m_key, m_label, higher_better in metric_specs:
            stat = _paired_metric_test(target_runs, base_runs, m_key)
            raw_rows.append(
                {
                    "comparison": f"{target_model} vs {base_name}",
                    "baseline": base_name,
                    "metric_key": m_key,
                    "metric_label": m_label,
                    "higher_is_better": higher_better,
                    **stat,
                }
            )

    # Hiệu chỉnh Holm-Bonferroni theo từng chỉ số trên các cặp so sánh
    for m_key, _, _ in metric_specs:
        idxs = [i for i, row in enumerate(raw_rows) if row["metric_key"] == m_key]
        p_adjs = holm_bonferroni([raw_rows[i]["p_raw"] for i in idxs])
        for i, p_adj in zip(idxs, p_adjs):
            raw_rows[i]["p_holm"] = p_adj
            raw_rows[i]["verdict"] = _verdict_text(
                raw_rows[i]["delta_mean"], p_adj, bool(raw_rows[i]["higher_is_better"])
            )
    return raw_rows
