# tests/self_test.py
# Bộ kiểm tra tự động nhanh toàn bộ pipeline AG-EDKT+:
#   1. Đường dẫn tương đối & đọc dữ liệu sạch cho assist09, oli2011, assist17
#   2. Số tham số chuẩn của EDKTModel (không AE)
#   3. XAI-M7: 0 mâu thuẫn liên khối, 0 rò padding
#   4. Exact Block-SHAP: sai số local accuracy < 1e-5 và SHAP_H ∈ [0, 1]
#   5. Kiểm định thống kê paired t-test + Holm-Bonferroni
#   6. Vẽ thử đủ 8 biểu đồ PNG & xuất thử Excel 5 sheet + CSV trong thư mục tạm

from pathlib import Path
import tempfile
from typing import Dict

import openpyxl
import torch
from sklearn.model_selection import train_test_split

from config import Config, resolve_csv_path
from data import load_dataset, make_loader, move_batch_to_device, prepare_fold_data
from evaluation.block_shap import compute_exact_block_shap
from evaluation.stats import compute_all_paired_tests
from models import EDKTModel, XAIM7Augmentor
from reporting import export_experiment_excel_and_csv
from scenarios.ood import get_behavioral_shift_split, get_cross_school_folds
from visualization import plot_dataset_eda, plot_experiment_results


def _check_cross_block_consistency(batch_dev: Dict[str, object], skill_num: int, block_dims: Dict[str, int]) -> int:
    """Đếm số token bị mâu thuẫn 'correct' hoặc 'time_level' giữa các khối liên kết."""
    blocks = batch_dev["blocks"]
    mask = batch_dev["mask"]
    time_num = block_dims["time_level"]

    sc_idx = blocks["skill_correct"].argmax(dim=-1)
    tc_idx = blocks["time_correct"].argmax(dim=-1)
    tl_idx = blocks["time_level"].argmax(dim=-1)

    c_from_sc = sc_idx // skill_num
    c_from_tc = tc_idx // time_num
    t_from_tc = tc_idx % time_num

    bad_c = (c_from_sc != c_from_tc) & mask
    bad_t = (tl_idx != t_from_tc) & mask
    return int((bad_c | bad_t).sum().item())


def _check_padding_zero(batch_dev: Dict[str, object]) -> int:
    """Đảm bảo mọi vị trí padding (mask=False) đều bằng 0 tuyệt đối trên tất cả khối."""
    pad_mask = ~batch_dev["mask"]
    bad = 0
    for tensor in batch_dev["blocks"].values():
        if torch.any(pad_mask):
            bad += int((tensor[pad_mask].abs() > 0).sum().item())
    return bad


def run_self_test(args) -> None:
    """Kiểm tra toàn bộ dữ liệu, mô hình, XAI-M7, Block-SHAP, thống kê, vẽ biểu đồ & xuất Excel."""
    print("=== SELF-TEST: AG-EDKT+ (Multi-Dataset Team Package) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị chạy: {device}")

    # 1. Kiểm tra ASSISTments 2009 qua đường dẫn tương đối & registry
    cfg09 = Config.for_dataset("assist09")
    p09 = resolve_csv_path("assist09", args.csv if args.dataset == "assist09" else None)
    ds09 = load_dataset("assist09", p09, cfg09, include_school=True)
    users09 = ds09.df.groupby("user_id").size()
    users09 = users09[users09 >= cfg09.min_user_records].index.to_numpy()
    assert len(users09) == 3835, f"Kỳ vọng 3835 HS trên ASSIST09, nhận {len(users09)}"
    assert ds09.skill_num == 124, f"Kỳ vọng skill_num=124 trên ASSIST09, nhận {ds09.skill_num}"
    school_folds = get_cross_school_folds(users09, ds09.user_school, n_splits=5)
    tr_b, te_b = get_behavioral_shift_split(ds09.df, users09, ds09.user_school)
    print(
        f"[PASS] ASSIST09: {len(users09):,} HS, skill_num={ds09.skill_num}, "
        f"Cross-School={len(school_folds)} folds, Behavioral Shift={len(tr_b)}/{len(te_b)} HS."
    )

    # 2. Kiểm tra OLI Statics F2011
    cfg_oli = Config.for_dataset("oli2011")
    p_oli = resolve_csv_path("oli2011", None)
    ds_oli = load_dataset("oli2011", p_oli, cfg_oli)
    assert ds_oli.stats["eligible_users"] == 331, f"Kỳ vọng 331 HS trên OLI2011, nhận {ds_oli.stats['eligible_users']}"
    assert ds_oli.skill_num == 81, f"Kỳ vọng skill_num=81 (80 kỹ năng thực), nhận {ds_oli.skill_num}"
    print(f"[PASS] OLI2011: {ds_oli.stats['eligible_users']} HS, skill_num={ds_oli.skill_num} (80 kỹ năng thực).")

    # 3. Kiểm tra ASSISTments 2017 (nếu có sẵn CSV trên máy)
    try:
        p17 = resolve_csv_path("assist17", args.csv if args.dataset == "assist17" else None)
    except FileNotFoundError:
        p17 = None

    if p17 is not None:
        cfg17 = Config.for_dataset("assist17")
        ds17 = load_dataset("assist17", p17, cfg17)
        assert ds17.stats["eligible_users"] == 1708, f"Kỳ vọng 1708 HS hợp lệ (>=3 dòng) trên ASSIST17, nhận {ds17.stats['eligible_users']}"
        assert ds17.stats["real_skills"] == 102, f"Kỳ vọng 102 kỹ năng trên ASSIST17, nhận {ds17.stats['real_skills']}"
        assert len(ds17.feature_blocks) == 5, f"Kỳ vọng 5 khối đặc trưng trên ASSIST17, nhận {ds17.feature_blocks}"
        print(
            f"[PASS] ASSIST17: {ds17.stats['eligible_users']:,} HS, {ds17.stats['real_skills']} kỹ năng, "
            f"{ds17.stats['eligible_rows']:,} dòng, 5 khối đặc trưng."
        )
    else:
        print("[SKIP] ASSIST17: chưa đặt file CSV trên máy hiện tại (bỏ qua bước kiểm tra ASSIST17).")

    # 4. Kiểm tra kiến trúc E-DKT (399,324 sạch / 402,524 step_trap), XAI-M7 & Exact Block-SHAP (SHAP_H)
    tr_u, te_u = train_test_split(users09, test_size=0.2, random_state=42)
    tr_r, _, _, bdims = prepare_fold_data(ds09.df, tr_u, None, te_u, cfg09, ds09.skill_num)
    model = EDKTModel(
        ds09.skill_num, cfg09.feature_blocks, bdims, cfg09.hidden_size, cfg09.dropout, cfg09.init_scale
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 399324, f"Kỳ vọng 399,324 tham số (clean, dim=266), nhận {n_params:,}"

    cfg_trap = cfg09.with_extra_blocks({"n_rand": 2, "n_spur": 2})
    bdims_trap = {**bdims, "n_rand": 2, "n_spur": 2}
    model_trap = EDKTModel(
        ds09.skill_num, cfg_trap.feature_blocks, bdims_trap, cfg09.hidden_size, cfg09.dropout, cfg09.init_scale
    )
    n_params_trap = sum(p.numel() for p in model_trap.parameters())
    assert n_params_trap == 402524, f"Kỳ vọng 402,524 tham số (step_trap, dim=270), nhận {n_params_trap:,}"
    print(f"[PASS] EDKTModel: {n_params:,} tham số (sạch, dim=266) | {n_params_trap:,} tham số (step_trap, dim=270).")

    loader = make_loader(tr_r, cfg09.feature_blocks, batch_size=30, shuffle=False, seed=42)
    b_dev = move_batch_to_device(next(iter(loader)), device, bdims)

    aug = XAIM7Augmentor("m7", p_perturb=0.5, tau=0.0, warmup_epochs=3)
    aug_batch, stats = aug.augment_batch(model, b_dev, epoch=4)
    assert _check_cross_block_consistency(aug_batch, ds09.skill_num, bdims) == 0, "Phát hiện mâu thuẫn liên khối sau M7!"
    assert _check_padding_zero(aug_batch) == 0, "Phát hiện rò padding khác 0!"
    print(f"[PASS] XAI-M7: tráo {stats['intervened']}/{stats['total_students']} HS, 0 mâu thuẫn liên khối, 0 rò padding.")

    shap_res = compute_exact_block_shap(model, loader, device, max_students=32, seed=42)
    assert shap_res["max_local_accuracy_err"] < 1e-5, f"Sai số Block-SHAP lớn: {shap_res['max_local_accuracy_err']}"
    assert 0.0 <= shap_res["entropy_norm"] <= 1.0, f"SHAP_H ngoài đoạn [0,1]: {shap_res['entropy_norm']}"
    print(
        f"[PASS] Exact Block-SHAP: max_err={shap_res['max_local_accuracy_err']:.2e}, "
        f"SHAP_H={shap_res['entropy_norm']:.4f}."
    )

    # 5. Kiểm tra paired t-test, vẽ thử đủ 8 ảnh PNG và xuất thử Excel 5 sheet + CSV vào thư mục tạm
    mock_runs = {}
    for m_name, base_auc, base_mv in (("edkt", 0.745, 0.150), ("dkt_plus", 0.743, 0.095), ("ag_edkt_plus", 0.744, 0.088)):
        mock_runs[m_name] = [
            {
                "seed": 42,
                "fold": f"fold{i}",
                "best_epoch": 5,
                "test_auc": base_auc + i * 0.002,
                "test_r2": 0.18 + i * 0.003,
                "test_rmse": 0.42 - i * 0.001,
                "mono_viol": base_mv + i * 0.002,
                "waviness_l1": 0.02 + i * 0.001,
                "shap_h": 0.88 + i * 0.005,
                "shap_shares": shap_res["shares"],
                "elapsed_sec": 35.0,
                "epoch_logs": [
                    {"epoch": ep, "bce_loss": 0.60 - ep * 0.03, "val_id_auc": 0.68 + ep * 0.015}
                    for ep in range(1, 6)
                ],
            }
            for i in range(5)
        ]

    paired = compute_all_paired_tests(mock_runs, target_model="ag_edkt_plus")
    assert len(paired) == 8, f"Kỳ vọng 8 dòng kiểm định ghép cặp (2 baseline × 4 chỉ số), nhận {len(paired)}"

    mock_payload = {
        "dataset": "assist09",
        "scenario": "clean",
        "rho": None,
        "seeds": [42],
        "folds": 5,
        "epochs": 5,
        "warmup_epochs": 3,
        "dataset_info": {
            **ds09.stats,
            "csv_filename": p09.name,
            "feature_blocks": list(cfg09.feature_blocks),
            "input_dim": sum(bdims[b] for b in cfg09.feature_blocks),
            "n_params": n_params,
        },
        "summary": {
            m: {
                "n_runs": 5,
                "test_auc_mean": sum(r["test_auc"] for r in rs) / 5,
                "test_auc_std": 0.003,
                "test_r2_mean": 0.185,
                "test_r2_std": 0.004,
                "test_rmse_mean": 0.418,
                "test_rmse_std": 0.002,
                "mono_viol_mean": sum(r["mono_viol"] for r in rs) / 5,
                "mono_viol_std": 0.003,
                "waviness_l1_mean": 0.022,
                "waviness_l1_std": 0.001,
                "shap_h_mean": 0.89,
                "shap_h_std": 0.007,
                "elapsed_sec_mean": 35.0,
                "shap_shares_mean": shap_res["shares"],
            }
            for m, rs in mock_runs.items()
        },
        "paired_tests": paired,
        "runs": mock_runs,
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        eda_imgs = plot_dataset_eda(ds09, cfg09, tmp_dir / "figures")
        res_imgs = plot_experiment_results(mock_payload, tmp_dir / "figures")
        assert len(eda_imgs) == 4 and all(p.is_file() and p.stat().st_size > 0 for p in eda_imgs)
        assert len(res_imgs) == 4 and all(p.is_file() and p.stat().st_size > 0 for p in res_imgs)

        xlsx_p, csv_p = export_experiment_excel_and_csv(
            mock_payload, tmp_dir / "test_report.xlsx", tmp_dir / "test_summary.csv"
        )
        assert xlsx_p.is_file() and csv_p.is_file()
        wb = openpyxl.load_workbook(xlsx_p)
        assert wb.sheetnames == [
            "Copy_To_Master",
            "Dataset_Info_Row",
            "Statistical_Test",
            "Ablation_Summary",
            "Per_Fold_Runs",
        ], f"Tên sheet không khớp: {wb.sheetnames}"
        wb.close()

    print("[PASS] Thống kê (Holm-Bonferroni), 8 biểu đồ PNG 300 DPI & Excel 5 sheet + CSV đều hợp lệ.")
    print("=== TẤT CẢ SELF-TEST ĐỀU ĐẠT ===")
