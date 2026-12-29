# visualization/plots.py
# Xuất trọn bộ 8 biểu đồ PNG 300 DPI với chữ TIẾNG ANH HỌC THUẬT chuẩn bài báo (hỗ trợ cả --bw):
#   Nhóm EDA (4 hình khám phá các cột trong dataset):
#     - eda_01_overview_correct_seqlen.png
#     - eda_02_time_and_skills.png
#     - eda_03_behavioral_columns.png
#     - eda_04_filter_summary.png
#   Nhóm Kết quả & XAI (4 hình so sánh mô hình):
#     - res_01_metrics_comparison.png
#     - res_02_learning_curves.png
#     - res_03_block_shap_attribution.png
#     - res_04_summary_table.png

import math
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from config import Config
from data.preprocessing import TimePreprocessor
from data.registry import LoadedDataset


# ---------------------------------------------------------------------------
# Cấu hình font đa nền tảng (Windows / Linux / macOS) & bảng màu học thuật
# ---------------------------------------------------------------------------

def _configure_matplotlib() -> None:
    """Ưu tiên Times New Roman nếu có trên máy Windows, tự lùi về DejaVu Serif nếu chạy Linux/macOS."""
    win_fonts = Path("C:/Windows/Fonts")
    loaded_tnr = False
    if win_fonts.is_dir():
        for fname in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
            fpath = win_fonts / fname
            if fpath.is_file():
                font_manager.fontManager.addfont(str(fpath))
                loaded_tnr = True

    plt.rcParams.update(
        {
            "font.family": "Times New Roman" if loaded_tnr else "DejaVu Serif",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
        }
    )


_configure_matplotlib()

# Tên hiển thị chuẩn tiếng Anh học thuật trên biểu đồ & bảng
MODEL_LABELS: Dict[str, str] = {
    "edkt": "E-DKT (Baseline)",
    "dkt_plus": "E-DKT + DKT+",
    "ag_edkt_plus": "AG-EDKT+ (Ours)",
    "m7": "E-DKT + M7",
    "m7_random_dktp": "M7 Random + DKT+",
    "oracle_m3": "Oracle M3",
}

# Bảng màu học thuật rõ ràng (colorblind-safe)
PALETTE_COLOR: Dict[str, str] = {
    "edkt": "#64748B",          # Slate gray (Baseline)
    "dkt_plus": "#D97706",      # Amber (DKT+)
    "ag_edkt_plus": "#1D4ED8",  # Academic Navy/Blue (Ours)
    "m7": "#0F766E",            # Teal
    "m7_random_dktp": "#7C3AED",# Violet
    "oracle_m3": "#B91C1C",     # Crimson
}

PALETTE_BW: Dict[str, str] = {
    "edkt": "#A3A3A3",
    "dkt_plus": "#595959",
    "ag_edkt_plus": "#171717",
    "m7": "#737373",
    "m7_random_dktp": "#BDBDBD",
    "oracle_m3": "#363636",
}


def _model_color(model_name: str, bw: bool = False) -> str:
    pal = PALETTE_BW if bw else PALETTE_COLOR
    return pal.get(model_name, "#334155")


def _eda_colors(bw: bool = False) -> Dict[str, str]:
    if bw:
        return {"primary": "#262626", "secondary": "#737373", "accent": "#111111", "soft": "#A3A3A3"}
    return {"primary": "#1E40AF", "secondary": "#0F766E", "accent": "#DC2626", "soft": "#60A5FA"}


# ---------------------------------------------------------------------------
# NHÓM 1: 4 BIỂU ĐỒ EDA KHÁM PHÁ CÁC CỘT TRONG DATASET (TIẾNG ANH)
# ---------------------------------------------------------------------------

def plot_dataset_eda(
    loaded: LoadedDataset,
    cfg: Config,
    out_dir: Path,
    bw: bool = False,
) -> List[Path]:
    """Vẽ và lưu 4 biểu đồ EDA tiếng Anh học thuật khám phá toàn bộ các cột trong dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    col = _eda_colors(bw)
    df = loaded.df.copy()
    stats = loaded.stats

    # Giữ nhóm học sinh đủ điều kiện (>= min_user_records) để khớp đúng dữ liệu đem train
    counts = df.groupby("user_id").size()
    elig_users = counts[counts >= cfg.min_user_records]
    df_elig = df[df["user_id"].isin(elig_users.index)].copy()

    # Tính cột time_level trên df_elig để trực quan hóa 4 mức thời gian
    tp = TimePreprocessor(boundaries=cfg.time_boundaries)
    df_elig = tp.fit_transform(df_elig)

    saved: List[Path] = []
    title_prefix = f"{loaded.name}"

    # -----------------------------------------------------------------------
    # EDA 1: Label Balance (Correct vs Incorrect) & Sequence Length Distribution
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    vc = df_elig["correct"].value_counts().reindex([0, 1], fill_value=0)
    total_rows = max(int(vc.sum()), 1)
    bar_cols = [col["soft"], col["primary"]]
    bars = axes[0].bar(["Incorrect (0)", "Correct (1)"], vc.to_numpy(), color=bar_cols, edgecolor="#222222", width=0.52)
    axes[0].set_title(f"{title_prefix} — Response Label Distribution", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Number of Interactions")
    axes[0].set_ylim(0, max(vc.max() * 1.18, 1))
    for bar, val in zip(bars, vc.to_numpy()):
        pct = val / total_rows * 100.0
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + vc.max() * 0.025,
            f"{val:,}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold",
        )

    seq_lens = elig_users.to_numpy(dtype=np.int64)
    p99 = max(int(np.percentile(seq_lens, 99)), 10)
    clipped = np.clip(seq_lens, 0, p99)
    axes[1].hist(clipped, bins=35, color=col["secondary"], alpha=0.85, edgecolor="#222222", linewidth=0.5)
    med_v = float(np.median(seq_lens))
    p95_v = float(np.percentile(seq_lens, 95))
    axes[1].axvline(med_v, color=col["accent"], ls="--", lw=1.6, label=f"Median = {med_v:.0f}")
    axes[1].axvline(min(p95_v, p99), color="#111111", ls=":", lw=1.6, label=f"P95 = {p95_v:.0f} (Max = {seq_lens.max()})")
    axes[1].set_title(f"{title_prefix} — Sequence Length Distribution (N = {len(seq_lens):,} Students)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel(f"Interactions per Student (clipped at P99 = {p99})")
    axes[1].set_ylabel("Number of Students")
    axes[1].legend(frameon=True, fontsize=9)

    fig.tight_layout()
    p1 = out_dir / "eda_01_overview_correct_seqlen.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(p1)

    # -----------------------------------------------------------------------
    # EDA 2: Response Time Distribution & Top-15 Most Frequent Skills
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    t_vals = pd.to_numeric(df_elig["time"], errors="coerce").dropna().to_numpy(dtype=np.float64)
    t_p98 = max(float(np.percentile(t_vals, 98)), 10.0) if len(t_vals) else 10.0
    axes[0].hist(np.clip(t_vals, 0, t_p98), bins=40, color=col["primary"], alpha=0.82, edgecolor="#222222", lw=0.45)
    t_med = float(np.median(t_vals)) if len(t_vals) else 0.0
    axes[0].axvline(t_med, color=col["accent"], ls="--", lw=1.5, label=f"Median = {t_med:.1f}s")
    axes[0].set_title(f"{title_prefix} — Response Time Distribution", fontsize=11, fontweight="bold")
    axes[0].set_xlabel(f"Response Time in Seconds (clipped at P98 = {t_p98:.0f}s)")
    axes[0].set_ylabel("Number of Interactions")
    axes[0].legend(frameon=True, fontsize=9)

    sk_grp = df_elig.groupby("skill_id")["correct"].agg(["count", "mean"]).sort_values("count", ascending=False).head(15)
    sk_grp = sk_grp.iloc[::-1]
    y_pos = np.arange(len(sk_grp))
    axes[1].barh(y_pos, sk_grp["count"].to_numpy(), color=col["secondary"], alpha=0.85, edgecolor="#222222", lw=0.5)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([f"Skill #{sid}" for sid in sk_grp.index], fontsize=8.5)
    axes[1].set_title(f"{title_prefix} — Top 15 Frequent Skills (with Accuracy)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Number of Interactions")
    max_cnt = max(int(sk_grp["count"].max()), 1)
    axes[1].set_xlim(0, max_cnt * 1.24)
    for yp, (_, row) in zip(y_pos, sk_grp.iterrows()):
        axes[1].text(
            row["count"] + max_cnt * 0.015,
            yp,
            f"{int(row['count']):,} ({row['mean']*100:.0f}%)",
            va="center", ha="left", fontsize=8.2,
        )

    fig.tight_layout()
    p2 = out_dir / "eda_02_time_and_skills.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved.append(p2)

    # -----------------------------------------------------------------------
    # EDA 3: Behavioral Feature Distributions & Accuracy Rate per Category
    # -----------------------------------------------------------------------
    beh_cols = ["time_level"]
    for c_name in loaded.feature_blocks:
        if c_name not in ("skill_correct", "time_correct", "time_level") and c_name in df_elig.columns:
            beh_cols.append(c_name)
    beh_cols = list(dict.fromkeys(beh_cols))

    n_cols = len(beh_cols)
    ncols_grid = min(3, max(1, n_cols))
    nrows_grid = math.ceil(n_cols / ncols_grid)
    fig, axes = plt.subplots(nrows_grid, ncols_grid, figsize=(4.6 * ncols_grid, 3.8 * nrows_grid))
    axes_arr = np.atleast_1d(axes).ravel()

    for ax_i, col_name in enumerate(beh_cols):
        ax = axes_arr[ax_i]
        grp = df_elig.groupby(col_name)["correct"].agg(["count", "mean"]).sort_index()
        if len(grp) > 15:
            grp = grp.sort_values("count", ascending=False).head(15).sort_index()
        x_idx = np.arange(len(grp))
        ax.bar(x_idx, grp["count"].to_numpy(), color=col["soft"], edgecolor="#222222", lw=0.6, width=0.58, label="Count")
        ax.set_xticks(x_idx)
        ax.set_xticklabels([str(v) for v in grp.index], fontsize=8.8)
        ax.set_title(f"Feature: {col_name}", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Interactions", color="#222222", fontsize=9)

        ax2 = ax.twinx()
        ax2.plot(x_idx, grp["mean"].to_numpy() * 100.0, color=col["accent"], marker="o", lw=1.8, ms=5.5, label="Accuracy (%)")
        ax2.set_ylim(-5, 108)
        ax2.set_ylabel("Accuracy (%)", color=col["accent"], fontsize=9)
        ax2.grid(False)
        for xi, rate in zip(x_idx, grp["mean"].to_numpy() * 100.0):
            ax2.text(xi, min(rate + 5.0, 99), f"{rate:.0f}%", ha="center", va="bottom", fontsize=8, color=col["accent"], fontweight="bold")

    for j in range(n_cols, len(axes_arr)):
        axes_arr[j].axis("off")

    fig.suptitle(f"{title_prefix} — Rich Behavioral Feature Distributions & Accuracy Rate", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p3 = out_dir / "eda_03_behavioral_columns.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved.append(p3)

    # -----------------------------------------------------------------------
    # EDA 4: Data Filtering Funnel & Summary Table
    # -----------------------------------------------------------------------
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.0, 4.4), gridspec_kw={"width_ratios": [1.0, 1.35]})

    stages = ["Raw CSV\nRows", "Filtered\nValid Rows", f"Training Pool\n(Users ≥ {cfg.min_user_records})"]
    stage_vals = [stats["raw_rows"], stats["filtered_rows"], stats["eligible_rows"]]
    y_st = np.arange(len(stages))[::-1]
    b_st = ax_l.barh(y_st, stage_vals, color=[col["soft"], col["secondary"], col["primary"]], edgecolor="#222222", height=0.52)
    ax_l.set_yticks(y_st)
    ax_l.set_yticklabels(stages, fontsize=9.5)
    ax_l.set_title(f"{title_prefix} — Preprocessing & Filtering Funnel", fontsize=11, fontweight="bold")
    ax_l.set_xlabel("Number of Interactions")
    max_s = max(max(stage_vals), 1)
    ax_l.set_xlim(0, max_s * 1.28)
    for bar, val in zip(b_st, stage_vals):
        pct = val / max(stats["raw_rows"], 1) * 100.0
        ax_l.text(val + max_s * 0.02, bar.get_y() + bar.get_height() / 2.0, f"{val:,}\n({pct:.1f}%)", va="center", fontsize=8.8, fontweight="bold")

    ax_r.axis("off")
    ax_r.set_title("Summary Statistics of Filtered Dataset", fontsize=11, fontweight="bold")
    blk_list = list(loaded.feature_blocks)
    blk_wrapped = "\n".join(", ".join(blk_list[i : i + 3]) for i in range(0, len(blk_list), 3))
    table_rows = [
        ["Eligible Students", f"{stats['eligible_users']:,}"],
        ["Active Skills (skill_num)", f"{stats['real_skills']} ({stats['skill_num']})"],
        ["Training/Eval Interactions", f"{stats['eligible_rows']:,}"],
        ["Correctness Rate (correct = 1)", f"{stats['positive_rate']*100:.2f}%"],
        ["Sequence Length (Median / P95 / Max)", f"{stats['seq_len_median']:.0f} / {stats['seq_len_p95']:.0f} / {stats['seq_len_max']}"],
        ["E-DKT Feature Blocks", blk_wrapped],
        ["Limits (max_seq_len / max_users)", f"{cfg.max_seq_len or 'Unclipped'} / {cfg.max_users or 'All'}"],
    ]
    tbl = ax_r.table(
        cellText=table_rows,
        colLabels=["Property", "Value"],
        colWidths=[0.46, 0.54],
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.0)
    tbl.scale(1.0, 1.65)
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#444444")
        if ri == 6 and "\n" in blk_wrapped:
            cell.set_height(cell.get_height() * 1.35)
        if ri == 0:
            cell.set_facecolor("#E2E8F0")
            cell.set_text_props(weight="bold", color="#111111")
        elif ri % 2 == 0:
            cell.set_facecolor("#F8FAFC")

    fig.tight_layout()
    p4 = out_dir / "eda_04_filter_summary.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved.append(p4)

    return saved


# ---------------------------------------------------------------------------
# NHÓM 2: 4 BIỂU ĐỒ KẾT QUẢ 3 MÔ HÌNH, ĐƯỜNG CONG HỌC, BLOCK-SHAP & ẢNH BẢNG (TIẾNG ANH)
# ---------------------------------------------------------------------------

def plot_experiment_results(
    payload: Dict[str, object],
    out_dir: Path,
    bw: bool = False,
) -> List[Path]:
    """Vẽ 4 biểu đồ tiếng Anh học thuật tổng hợp kết quả thực nghiệm & giải thích XAI."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = str(payload["dataset"])
    scenario = str(payload["scenario"])
    summary: Dict[str, Dict[str, object]] = payload["summary"]
    runs: Dict[str, List[Dict[str, object]]] = payload["runs"]
    models = [m for m in summary.keys() if runs.get(m)]
    if not models:
        return []

    saved: List[Path] = []
    labels = [MODEL_LABELS.get(m, m) for m in models]
    colors = [_model_color(m, bw=bw) for m in models]
    n_runs = int(summary[models[0]]["n_runs"])
    run_word = "run" if n_runs == 1 else "runs"

    # -----------------------------------------------------------------------
    # RES 1: 5 Standard KT Metrics Comparison (AUC(N), R², RMSE, mono_viol, SHAP_H)
    # -----------------------------------------------------------------------
    metric_specs = [
        ("test_auc", "AUC(N) ↑", True),
        ("test_r2", "R² ↑", True),
        ("test_rmse", "RMSE ↓", False),
        ("mono_viol", "mono_viol ↓", False),
        ("shap_h", "SHAP_H ↑", True),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(16.0, 4.1))
    x = np.arange(len(models))

    for ax, (mk, title, _) in zip(axes, metric_specs):
        means = [summary[m].get(f"{mk}_mean") for m in models]
        stds = [summary[m].get(f"{mk}_std") or 0.0 for m in models]
        valid_vals = [v for v in means if v is not None]
        if not valid_vals:
            ax.set_title(f"{title}\n(N/A)", fontsize=10)
            ax.axis("off")
            continue
        plot_means = [v if v is not None else 0.0 for v in means]
        bars = ax.bar(
            x, plot_means, yerr=stds, capsize=4, color=colors,
            edgecolor="#222222", lw=0.8, width=0.58, error_kw={"lw": 1.1},
        )
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        lo = min(m - s for m, s in zip(plot_means, stds))
        hi = max(m + s for m, s in zip(plot_means, stds))
        span = max(hi - lo, 0.02)
        ymin = max(0.0, lo - span * 0.35) if lo >= 0 else (lo - span * 0.30)
        ax.set_ylim(ymin, hi + span * 0.42)
        for bar, val, sd in zip(bars, means, stds):
            if val is not None:
                y_txt = (val + sd + span * 0.06) if val >= 0 else (val - sd - span * 0.14)
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_txt,
                    f"{val:.4f}",
                    ha="center", va="bottom", fontsize=8.2, fontweight="bold",
                )

    fig.suptitle(
        f"Comparison of KT Evaluation Metrics — {dataset} ({scenario}, n = {n_runs} {run_word})",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p1 = out_dir / "res_01_metrics_comparison.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(p1)

    # -----------------------------------------------------------------------
    # RES 2: Learning Curves (Training BCE Loss & Validation AUC per Epoch)
    # -----------------------------------------------------------------------
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    warmup_ep = int(payload.get("warmup_epochs", 3))
    has_curves = False

    for m, lbl, col_m in zip(models, labels, colors):
        curves_loss = []
        curves_auc = []
        for rec in runs[m]:
            elogs = rec.get("epoch_logs") or []
            if elogs:
                curves_loss.append([float(e["bce_loss"]) for e in elogs])
                curves_auc.append([float(e["val_id_auc"]) for e in elogs])
        if not curves_loss:
            continue
        has_curves = True
        arr_l = np.asarray(curves_loss, dtype=np.float64)
        arr_a = np.asarray(curves_auc, dtype=np.float64)
        eps = np.arange(1, arr_l.shape[1] + 1)
        m_l, s_l = arr_l.mean(axis=0), arr_l.std(axis=0)
        m_a, s_a = arr_a.mean(axis=0), arr_a.std(axis=0)

        lw = 2.2 if m == "ag_edkt_plus" else 1.6
        ax_l.plot(eps, m_l, label=lbl, color=col_m, lw=lw, marker="o", ms=3.5)
        ax_r.plot(eps, m_a, label=lbl, color=col_m, lw=lw, marker="o", ms=3.5)
        if arr_l.shape[0] > 1:
            ax_l.fill_between(eps, m_l - s_l, m_l + s_l, color=col_m, alpha=0.14)
            ax_r.fill_between(eps, m_a - s_a, m_a + s_a, color=col_m, alpha=0.14)

    if has_curves:
        for ax, ttl, ylab in (
            (ax_l, "Training Loss (BCE)", "BCE Loss"),
            (ax_r, "Validation Performance (Val AUC)", "Validation AUC"),
        ):
            if int(payload.get("epochs", 25)) > warmup_ep:
                ax.axvline(
                    warmup_ep + 1,
                    color="#DC2626" if not bw else "#111111",
                    ls="--",
                    lw=1.2,
                    label=f"XAI-M7 On (ep {warmup_ep + 1})",
                )
            ax.set_title(ttl, fontsize=11, fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylab)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend(frameon=True, fontsize=8.8)
        fig.suptitle(f"Learning Curves — {dataset} ({scenario})", fontsize=12, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p2 = out_dir / "res_02_learning_curves.png"
        fig.savefig(p2, dpi=300)
        saved.append(p2)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # RES 3: Exact Block-SHAP Attribution Share across Feature Blocks
    # -----------------------------------------------------------------------
    shap_models = [m for m in models if summary[m].get("shap_shares_mean")]
    if shap_models:
        blk_names = list(summary[shap_models[0]]["shap_shares_mean"].keys())
        fig, ax = plt.subplots(figsize=(max(8.5, 1.5 * len(blk_names)), 4.6))
        x_b = np.arange(len(blk_names))
        width = 0.72 / max(len(shap_models), 1)
        for i, m in enumerate(shap_models):
            sh_map = summary[m]["shap_shares_mean"]
            vals = [float(sh_map.get(b, 0.0)) * 100.0 for b in blk_names]
            sh_h = summary[m].get("shap_h_mean")
            leg = f"{MODEL_LABELS.get(m, m)} (SHAP_H={sh_h:.3f})" if sh_h is not None else MODEL_LABELS.get(m, m)
            offset = (i - (len(shap_models) - 1) / 2.0) * width
            bars = ax.bar(x_b + offset, vals, width=width, label=leg, color=_model_color(m, bw=bw), edgecolor="#222222", lw=0.7)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)

        ax.set_xticks(x_b)
        ax.set_xticklabels(blk_names, fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Exact Block-SHAP Attribution Share (%)")
        ax.set_ylim(0, min(108, max(50, ax.get_ylim()[1] * 1.15)))
        ax.set_title(f"Feature Group Attribution (Exact Block-SHAP) — {dataset} ({scenario})", fontsize=11.5, fontweight="bold")
        ax.legend(frameon=True, fontsize=9)
        fig.tight_layout()
        p3 = out_dir / "res_03_block_shap_attribution.png"
        fig.savefig(p3, dpi=300)
        plt.close(fig)
        saved.append(p3)

    # -----------------------------------------------------------------------
    # RES 4: Publication-Ready Summary Table Image
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12.2, 1.35 + 0.52 * len(models)))
    ax.axis("off")
    ax.set_title(
        f"Summary of Experimental Results — {dataset} ({scenario}, n = {n_runs} {run_word})",
        fontsize=11.8, fontweight="bold", pad=8,
    )

    col_headers = ["Model", "AUC(N) ↑", "R² ↑", "RMSE ↓", "mono_viol ↓", "SHAP_H ↑", "w1 ↓", "Time (s)"]
    best_val = {}
    for mk, higher in (
        ("test_auc", True), ("test_r2", True), ("test_rmse", False),
        ("mono_viol", False), ("shap_h", True), ("waviness_l1", False),
    ):
        cand = [summary[m].get(f"{mk}_mean") for m in models if summary[m].get(f"{mk}_mean") is not None]
        if cand:
            best_val[mk] = max(cand) if higher else min(cand)

    def _fmt_ms(m_name: str, key: str) -> str:
        mv = summary[m_name].get(f"{key}_mean")
        sv = summary[m_name].get(f"{key}_std")
        if mv is None:
            return "—"
        return f"{mv:.4f} ± {sv:.4f}" if sv is not None else f"{mv:.4f}"

    cell_text = []
    for m in models:
        tm = summary[m].get("elapsed_sec_mean")
        cell_text.append([
            MODEL_LABELS.get(m, m),
            _fmt_ms(m, "test_auc"),
            _fmt_ms(m, "test_r2"),
            _fmt_ms(m, "test_rmse"),
            _fmt_ms(m, "mono_viol"),
            _fmt_ms(m, "shap_h"),
            _fmt_ms(m, "waviness_l1"),
            f"{tm:.1f}s" if tm is not None else "—",
        ])

    tbl = ax.table(cellText=cell_text, colLabels=col_headers, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.2)
    tbl.scale(1.0, 1.75)

    metric_order = ["test_auc", "test_r2", "test_rmse", "mono_viol", "shap_h", "waviness_l1"]
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#444444")
        if ri == 0:
            cell.set_facecolor("#1E293B" if not bw else "#262626")
            cell.set_text_props(weight="bold", color="#FFFFFF")
        else:
            m_idx = ri - 1
            if models[m_idx] == "ag_edkt_plus":
                cell.set_facecolor("#EFF6FF" if not bw else "#EFEFEF")
            elif ri % 2 == 0:
                cell.set_facecolor("#F8FAFC")
            if ci == 0 and models[m_idx] == "ag_edkt_plus":
                cell.set_text_props(weight="bold")
            if 1 <= ci <= 6:
                mk = metric_order[ci - 1]
                mv = summary[models[m_idx]].get(f"{mk}_mean")
                if mv is not None and mk in best_val and abs(mv - best_val[mk]) < 1e-12:
                    cell.set_text_props(weight="bold", color="#1D4ED8" if not bw else "#000000")

    fig.tight_layout()
    p4 = out_dir / "res_04_summary_table.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved.append(p4)

    return saved
