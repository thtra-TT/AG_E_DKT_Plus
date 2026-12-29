# reporting/excel_exporter.py
# Xuất file Excel & CSV riêng vào results/<dataset>/ với tiêu đề TIẾNG ANH HỌC THUẬT (KHÔNG chạm file Excel tổng).
# Sheet đầu tiên `Copy_To_Master` xếp đúng 100% thứ tự 30 cột của bảng tổng 13 bộ để copy-paste 1 lần là xong!

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


FONT_NAME = "Times New Roman"
f_title = Font(name=FONT_NAME, size=12, bold=True, color="111111")
f_note = Font(name=FONT_NAME, size=10, italic=True, color="444444")
f_hdr = Font(name=FONT_NAME, size=10, bold=True, color="111111")
f_cell = Font(name=FONT_NAME, size=10, color="111111")
f_bold = Font(name=FONT_NAME, size=10, bold=True, color="111111")

thin = Side(style="thin", color="555555")
med = Side(style="medium", color="111111")
b_thin = Border(left=thin, right=thin, top=thin, bottom=thin)
b_hdr = Border(left=thin, right=thin, top=med, bottom=med)

fill_left = PatternFill("solid", fgColor="E9ECEF")
fill_ag = PatternFill("solid", fgColor="D9E8FB")
fill_edkt = PatternFill("solid", fgColor="EDEDED")
fill_dktp = PatternFill("solid", fgColor="F5EFE6")
fill_sub = PatternFill("solid", fgColor="F7F7F7")

al_c = Alignment(horizontal="center", vertical="center", wrap_text=True)
al_l = Alignment(horizontal="left", vertical="center", wrap_text=True)

# 5 metric pairs aligned 1:1 with the 13-dataset master table
MASTER_METRICS = (
    ("test_auc", "AUC(N) ↑", "AUC(N) std"),
    ("test_r2", "R² ↑", "R² std"),
    ("test_rmse", "RMSE ↓", "RMSE std"),
    ("mono_viol", "mono_viol ↓", "mono_viol std"),
    ("shap_h", "SHAP_H ↑", "SHAP_H std"),
)


def _build_copy_to_master_sheet(wb: openpyxl.Workbook, payload: Dict[str, object]) -> None:
    """Sheet 1: Single row aligned with the 13-dataset master workbook (copy E6:AH6 directly)."""
    ws = wb.active
    ws.title = "Copy_To_Master"

    dataset = str(payload["dataset"])
    scenario = str(payload["scenario"])
    ds_info = payload.get("dataset_info", {})
    summary = payload.get("summary", {})

    ws["A1"] = f"COPY-READY ROW FOR MASTER BENCHMARK TABLE — {dataset} ({scenario})"
    ws["A1"].font = f_title
    ws["A2"] = "Tip: Select cells E6:AH6 (30 metric values across all 3 models), press Ctrl+C, and paste directly into the dataset row of the master Excel workbook."
    ws["A2"].font = f_note

    left_cols = [
        (1, "Dataset", 22),
        (2, "Scenario", 12),
        (3, "#Users / #Skills", 18),
        (4, "#Blocks (dim)", 15),
    ]
    for ci, ttl, w in left_cols:
        ws.merge_cells(start_row=4, start_column=ci, end_row=5, end_column=ci)
        c = ws.cell(4, ci, ttl)
        c.font, c.alignment, c.fill = f_hdr, al_c, fill_left
        ws.cell(4, ci).border = b_hdr
        ws.cell(5, ci).border = b_hdr
        ws.column_dimensions[get_column_letter(ci)].width = w

    groups = [
        ("ag_edkt_plus", "AG-EDKT+ (E-DKT + XAI-M7 + DKT+) — Ours", fill_ag),
        ("edkt", "E-DKT (Baseline — BCE only)", fill_edkt),
        ("dkt_plus", "E-DKT + DKT+ (Yeung & Yeung, 2018)", fill_dktp),
    ]
    cur_c = 5
    for _, m_title, grp_fill in groups:
        end_c = cur_c + len(MASTER_METRICS) * 2 - 1
        ws.merge_cells(start_row=4, start_column=cur_c, end_row=4, end_column=end_c)
        c_top = ws.cell(4, cur_c, m_title)
        c_top.font, c_top.alignment = f_hdr, al_c
        for cc in range(cur_c, end_c + 1):
            ws.cell(4, cc).fill = grp_fill
            ws.cell(4, cc).border = b_hdr

        for _, h_mean, h_std in MASTER_METRICS:
            for off, h_txt in enumerate((h_mean, h_std)):
                cell = ws.cell(5, cur_c + off, h_txt)
                cell.font, cell.alignment, cell.fill, cell.border = f_hdr, al_c, fill_sub, b_hdr
                ws.column_dimensions[get_column_letter(cur_c + off)].width = 11.4
            cur_c += 2

    ws.row_dimensions[4].height = 24
    ws.row_dimensions[5].height = 26

    # Row 6: Values ready to copy
    r = 6
    ws.row_dimensions[r].height = 28
    hs_kc = f"{ds_info.get('eligible_users', 0):,} / {ds_info.get('real_skills', 0)}"
    n_blk = len(ds_info.get("feature_blocks", []))
    in_dim = ds_info.get("input_dim", "?")
    blk_dim = f"{n_blk} ({in_dim}-d)"

    for ci, val in enumerate((dataset, scenario, hs_kc, blk_dim), 1):
        c = ws.cell(r, ci, val)
        c.font = f_bold if ci == 1 else f_cell
        c.alignment = al_l if ci == 1 else al_c
        c.border = b_thin

    cur_c = 5
    for m_key, _, _ in groups:
        ms = summary.get(m_key, {})
        for mk, _, _ in MASTER_METRICS:
            cm = ws.cell(r, cur_c, ms.get(f"{mk}_mean"))
            cs = ws.cell(r, cur_c + 1, ms.get(f"{mk}_std"))
            for cell in (cm, cs):
                cell.font, cell.alignment, cell.border = f_cell, al_c, b_thin
                cell.number_format = "0.0000"
            cur_c += 2

    ws.freeze_panes = "E6"


def _build_dataset_info_sheet(wb: openpyxl.Workbook, payload: Dict[str, object]) -> None:
    """Sheet 2: Dataset statistics & runtime summary."""
    ws = wb.create_sheet("Dataset_Info_Row")
    ds = payload.get("dataset_info", {})
    summary = payload.get("summary", {})

    ws["A1"] = f"DATASET STATISTICS & RUNTIME SUMMARY — {payload['dataset']}"
    ws["A1"].font = f_title

    rows = [
        ("Dataset", payload["dataset"], None),
        ("Source CSV file", ds.get("csv_filename", ""), None),
        ("Raw CSV rows", ds.get("raw_rows"), "#,##0"),
        ("Filtered valid rows", ds.get("filtered_rows"), "#,##0"),
        ("Eligible users (>= 3 interactions)", ds.get("eligible_users"), "#,##0"),
        ("Training/Eval interactions", ds.get("eligible_rows"), "#,##0"),
        ("Active skills (skill_num)", f"{ds.get('real_skills')} ({ds.get('skill_num')})", None),
        ("Correctness rate (correct = 1)", round(float(ds.get("positive_rate", 0.0)), 4), "0.0000"),
        ("Sequence length (Median / P95 / Max)", f"{ds.get('seq_len_median', 0):.0f} / {ds.get('seq_len_p95', 0):.0f} / {ds.get('seq_len_max', 0)}", None),
        ("Feature blocks & input dim", f"{len(ds.get('feature_blocks', []))} ({ds.get('input_dim')}-d)", None),
        ("Feature block names", ", ".join(ds.get("feature_blocks", [])), None),
        ("E-DKT / AG-EDKT+ parameters", ds.get("n_params"), "#,##0"),
        ("E-DKT runtime (s/fold)", summary.get("edkt", {}).get("elapsed_sec_mean"), "0.0"),
        ("E-DKT + DKT+ runtime (s/fold)", summary.get("dkt_plus", {}).get("elapsed_sec_mean"), "0.0"),
        ("AG-EDKT+ runtime (s/fold)", summary.get("ag_edkt_plus", {}).get("elapsed_sec_mean"), "0.0"),
    ]
    ws.column_dimensions["A"].width = 36
    ws.column_dimensions["B"].width = 56
    for idx, (k, v, num_fmt) in enumerate(rows, 3):
        ws.row_dimensions[idx].height = 22
        ck = ws.cell(idx, 1, k)
        cv = ws.cell(idx, 2, v)
        ck.font, ck.alignment, ck.fill, ck.border = f_hdr, al_l, fill_left, b_thin
        cv.font, cv.alignment, cv.border = f_cell, al_l, b_thin
        if num_fmt and v is not None:
            cv.number_format = num_fmt


def _build_stat_sheet(wb: openpyxl.Workbook, payload: Dict[str, object]) -> None:
    """Sheet 3: Fold-paired statistical tests (paired t-test + Holm-Bonferroni + Cohen's dz)."""
    ws = wb.create_sheet("Statistical_Test")
    ws["A1"] = f"FOLD-PAIRED STATISTICAL TESTS — {payload['dataset']}"
    ws["A1"].font = f_title

    headers = [
        ("Comparison", 26), ("Metric", 13), ("Pairs", 9),
        ("Mean Diff (Δ)", 15), ("Std(Δ)", 12), ("t-stat", 11),
        ("p_raw", 12), ("p_holm", 12), ("Cohen's dz", 13), ("Conclusion", 30),
    ]
    ws.row_dimensions[3].height = 24
    for ci, (h, w) in enumerate(headers, 1):
        c = ws.cell(3, ci, h)
        c.font, c.alignment, c.fill, c.border = f_hdr, al_c, fill_left, b_hdr
        ws.column_dimensions[get_column_letter(ci)].width = w

    for idx, row in enumerate(payload.get("paired_tests", []), 4):
        ws.row_dimensions[idx].height = 22
        vals = [
            row["comparison"], row["metric_label"], row["n_pairs"],
            row["delta_mean"], row["delta_std"], row["t_stat"],
            row["p_raw"], row["p_holm"], row["cohen_dz"], row["verdict"],
        ]
        for ci, v in enumerate(vals, 1):
            c = ws.cell(idx, ci, v)
            c.font = f_cell
            c.alignment = al_l if ci in (1, 10) else al_c
            c.border = b_thin
            if ci in (4, 5):
                c.number_format = "+0.0000;-0.0000;0.0000" if ci == 4 else "0.0000"
            elif ci in (6, 7, 8, 9):
                c.number_format = "0.0000"


def _build_ablation_and_runs_sheets(wb: openpyxl.Workbook, payload: Dict[str, object]) -> None:
    """Sheet 4 & 5: Ablation summary (including w1 & per-block SHAP) and per-fold run logs."""
    summary = payload.get("summary", {})
    runs = payload.get("runs", {})

    # Sheet 4: Ablation_Summary
    ws4 = wb.create_sheet("Ablation_Summary")
    ws4["A1"] = f"MODEL SUMMARY & EXACT BLOCK-SHAP SHARES — {payload['dataset']}"
    ws4["A1"].font = f_title

    blk_names: List[str] = list(payload.get("dataset_info", {}).get("feature_blocks", []))
    h4 = [
        "Model", "n_runs", "AUC(N)", "AUC(N) std", "R²", "R² std",
        "RMSE", "RMSE std", "mono_viol", "mono_viol std",
        "SHAP_H", "SHAP_H std", "w1 (ref)", "Time (s)",
    ] + [f"SHAP({b})" for b in blk_names]

    ws4.row_dimensions[3].height = 24
    for ci, h in enumerate(h4, 1):
        c = ws4.cell(3, ci, h)
        c.font, c.alignment, c.fill, c.border = f_hdr, al_c, fill_left, b_hdr
        ws4.column_dimensions[get_column_letter(ci)].width = 16 if ci == 1 else 13.0

    for idx, (m_name, ms) in enumerate(summary.items(), 4):
        ws4.row_dimensions[idx].height = 22
        sh_map = ms.get("shap_shares_mean") or {}
        vals = [
            m_name, ms.get("n_runs"),
            ms.get("test_auc_mean"), ms.get("test_auc_std"),
            ms.get("test_r2_mean"), ms.get("test_r2_std"),
            ms.get("test_rmse_mean"), ms.get("test_rmse_std"),
            ms.get("mono_viol_mean"), ms.get("mono_viol_std"),
            ms.get("shap_h_mean"), ms.get("shap_h_std"),
            ms.get("waviness_l1_mean"), ms.get("elapsed_sec_mean"),
        ] + [sh_map.get(b) for b in blk_names]
        for ci, v in enumerate(vals, 1):
            c = ws4.cell(idx, ci, v)
            c.font = f_bold if m_name == "ag_edkt_plus" and ci == 1 else f_cell
            c.alignment = al_l if ci == 1 else al_c
            c.border = b_thin
            if ci >= 3:
                c.number_format = "0.0" if ci == 14 else "0.0000"

    # Sheet 5: Per_Fold_Runs
    ws5 = wb.create_sheet("Per_Fold_Runs")
    ws5["A1"] = f"PER-FOLD / PER-SEED RUN DETAILS — {payload['dataset']}"
    ws5["A1"].font = f_title
    h5 = [
        "Model", "Seed", "Fold", "Best Epoch",
        "AUC(N)", "R²", "RMSE", "mono_viol", "SHAP_H", "w1", "Time (s)",
    ]
    ws5.row_dimensions[3].height = 24
    for ci, h in enumerate(h5, 1):
        c = ws5.cell(3, ci, h)
        c.font, c.alignment, c.fill, c.border = f_hdr, al_c, fill_left, b_hdr
        ws5.column_dimensions[get_column_letter(ci)].width = 16 if ci == 1 else 12.5

    cur_r = 4
    for m_name, rlist in runs.items():
        for rec in rlist:
            ws5.row_dimensions[cur_r].height = 20
            vals = [
                m_name, rec.get("seed"), rec.get("fold"), rec.get("best_epoch"),
                rec.get("test_auc"), rec.get("test_r2"), rec.get("test_rmse"),
                rec.get("mono_viol"), rec.get("shap_h"), rec.get("waviness_l1"),
                rec.get("elapsed_sec"),
            ]
            for ci, v in enumerate(vals, 1):
                c = ws5.cell(cur_r, ci, v)
                c.font, c.alignment, c.border = f_cell, al_l if ci == 1 else al_c, b_thin
                if ci >= 5:
                    c.number_format = "0.0" if ci == 11 else "0.0000"
            cur_r += 1


def export_experiment_excel_and_csv(
    payload: Dict[str, object],
    out_xlsx: Path,
    out_csv: Path,
) -> Tuple[Path, Path]:
    """Xuất đồng thời file Excel riêng (5 sheet tiếng Anh) và file CSV bảng phẳng cho dataset vừa chạy."""
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    _build_copy_to_master_sheet(wb, payload)
    _build_dataset_info_sheet(wb, payload)
    _build_stat_sheet(wb, payload)
    _build_ablation_and_runs_sheets(wb, payload)
    wb.save(out_xlsx)

    summary = payload.get("summary", {})
    fieldnames = [
        "dataset", "scenario", "model", "n_runs",
        "auc_mean", "auc_std", "r2_mean", "r2_std",
        "rmse_mean", "rmse_std", "mono_viol_mean", "mono_viol_std",
        "shap_h_mean", "shap_h_std", "w1_mean", "elapsed_sec_mean",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m_name, ms in summary.items():
            writer.writerow(
                {
                    "dataset": payload["dataset"],
                    "scenario": payload["scenario"],
                    "model": m_name,
                    "n_runs": ms.get("n_runs"),
                    "auc_mean": ms.get("test_auc_mean"),
                    "auc_std": ms.get("test_auc_std"),
                    "r2_mean": ms.get("test_r2_mean"),
                    "r2_std": ms.get("test_r2_std"),
                    "rmse_mean": ms.get("test_rmse_mean"),
                    "rmse_std": ms.get("test_rmse_std"),
                    "mono_viol_mean": ms.get("mono_viol_mean"),
                    "mono_viol_std": ms.get("mono_viol_std"),
                    "shap_h_mean": ms.get("shap_h_mean"),
                    "shap_h_std": ms.get("shap_h_std"),
                    "w1_mean": ms.get("waviness_l1_mean"),
                    "elapsed_sec_mean": ms.get("elapsed_sec_mean"),
                }
            )
    return out_xlsx, out_csv
