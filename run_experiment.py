# CLI chạy thực nghiệm AG-EDKT+ (E-DKT + DKT+ + XAI-M7) chuẩn hóa cho toàn nhóm.
# Mặc định chỉ cần 1 lệnh ngắn gọn để chạy tuần tự cả 3 mô hình (E-DKT, E-DKT+DKT+, AG-EDKT+),
# tự động xả VRAM sau mỗi mô hình, xuất 8 biểu đồ học thuật + Excel riêng sẵn copy + CSV + JSON:
#   python run_experiment.py --dataset assist17
#   python run_experiment.py --dataset assist17 --eda-only
#   python run_experiment.py --dataset assist17 --quick
#   python run_experiment.py --self-test

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import KFold, train_test_split

from config import Config, RESULTS_DIR, resolve_csv_path
from data import AVAILABLE_DATASETS, load_dataset, make_loader, prepare_fold_data
from evaluation.block_shap import compute_exact_block_shap
from evaluation.metrics import compute_pedagogical_metrics, evaluate_model
from evaluation.stats import compute_all_paired_tests
from reporting import export_experiment_excel_and_csv
from scenarios.ood import (
    get_behavioral_shift_split,
    get_cross_school_folds,
    make_real_school_tier_splits,
)
from scenarios.traps import (
    make_multi_trap_splits,
    make_persist_trap_splits,
    make_step_trap_splits,
)
from tests.self_test import run_self_test
from training.trainer import VALID_MODELS, train_one_model
from visualization import plot_dataset_eda, plot_experiment_results


SCENARIOS = (
    "clean",
    "step_trap",
    "persist_trap",
    "multi_trap",
    "ood_school",
    "ood_behavior",
    "ood_school_tier",
)


def _clean_float(x: Optional[float]) -> Optional[float]:
    """Chuyển NaN/Inf thành None để xuất JSON chuẩn RFC-8259 (allow_nan=False)."""
    if x is None:
        return None
    val = float(x)
    return val if math.isfinite(val) else None


def _mean_std(vals: Sequence[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    arr = np.asarray(
        [float(v) for v in vals if v is not None and math.isfinite(float(v))],
        dtype=np.float64,
    )
    if len(arr) == 0:
        return None, None
    mean_v = float(arr.mean())
    std_v = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return mean_v, std_v


def _sanitize_epoch_logs(epoch_logs: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Làm sạch các trường số trong epoch_logs để lưu JSON an toàn (không chứa NaN)."""
    cleaned: List[Dict[str, object]] = []
    for row in epoch_logs:
        cleaned.append(
            {
                "epoch": int(row["epoch"]),
                "bce_loss": _clean_float(row.get("bce_loss")),
                "dktp_loss": _clean_float(row.get("dktp_loss")),
                "m3_loss": _clean_float(row.get("m3_loss")),
                "det_p": _clean_float(row.get("det_p")),
                "val_id_auc": _clean_float(row.get("val_id_auc")),
                "val_shifted_auc": _clean_float(row.get("val_shifted_auc")),
            }
        )
    return cleaned


def _build_folds(
    loaded,
    scenario: str,
    cfg: Config,
    n_folds: int,
    seed: int = 42,
):
    """Tạo danh sách (fold_name, train_users, test_users) đúng theo kịch bản sạch hoặc OOD."""
    counts = loaded.df.groupby("user_id").size()
    eligible_users = counts[counts >= cfg.min_user_records].index.to_numpy()

    if scenario in ("ood_school", "ood_behavior", "ood_school_tier"):
        if loaded.user_school is None:
            raise ValueError(
                f"Kịch bản '{scenario}' cần thông tin trường học (school_id), "
                f"nhưng dataset '{loaded.name}' không có cột này."
            )
        if scenario == "ood_school":
            folds = [
                (f"fold{i}", tr, te)
                for i, (tr, te) in enumerate(get_cross_school_folds(eligible_users, loaded.user_school, 5))
            ]
        elif scenario == "ood_behavior":
            if "first_action" not in loaded.df.columns:
                raise ValueError(f"Kịch bản 'ood_behavior' cần cột 'first_action' nhưng '{loaded.name}' không có.")
            tr_u, te_u = get_behavioral_shift_split(loaded.df, eligible_users, loaded.user_school)
            folds = [("behavior_shift", tr_u, te_u)]
        else:
            tr_u, te_u = get_cross_school_folds(eligible_users, loaded.user_school, 4)[0]
            folds = [("school_tier", tr_u, te_u)]
    else:
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        folds = [
            (f"fold{i}", eligible_users[tr_i], eligible_users[te_i])
            for i, (tr_i, te_i) in enumerate(kf.split(eligible_users))
        ]

    return folds[:n_folds]


def _scenario_trap_setup(scenario: str, rho_arg: Optional[float]) -> Tuple[Optional[float], Dict[str, int], Tuple[str, ...]]:
    """Trả về (rho_eff, extra_blocks, trap_cols) ứng với từng kịch bản thực nghiệm."""
    if scenario == "clean":
        return None, {}, ()
    if scenario == "step_trap":
        return (0.80 if rho_arg is None else rho_arg), {"n_rand": 2, "n_spur": 2}, ("n_spur",)
    if scenario == "persist_trap":
        return (0.90 if rho_arg is None else rho_arg), {"n_rand": 2, "n_persist": 4}, ("n_persist",)
    if scenario == "multi_trap":
        return (0.80 if rho_arg is None else rho_arg), {"n_rand": 2, "n_spur1": 2, "n_spur2": 2}, ("n_spur1", "n_spur2")
    if scenario == "ood_school_tier":
        return None, {"school_tier": 5}, ("school_tier",)
    return None, {}, ()


def _release_gpu_memory() -> None:
    """Giải phóng bộ nhớ đệm GPU sau mỗi mô hình để máy chạy liên tiếp 3 model vẫn nhẹ VRAM."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy thực nghiệm AG-EDKT+ (E-DKT, E-DKT+DKT+, AG-EDKT+) trên nhiều bộ dữ liệu KT."
    )
    parser.add_argument("--self-test", action="store_true", help="Chạy kiểm tra tự động toàn bộ mã nguồn.")
    parser.add_argument("--dataset", choices=AVAILABLE_DATASETS, default="assist09", help="Tên bộ dữ liệu đã đăng ký.")
    parser.add_argument("--scenario", choices=SCENARIOS, default="clean", help="Mặc định 'clean' (không tạo bẫy).")
    parser.add_argument("--rho", type=float, default=None, help="Độ mạnh bẫy (chỉ dùng khi chạy kịch bản bẫy).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["edkt", "dkt_plus", "ag_edkt_plus"],
        help="Danh sách mô hình chạy tuần tự (mặc định: edkt dkt_plus ag_edkt_plus).",
    )
    parser.add_argument("--folds", type=int, default=5, help="Số fold chạy (mặc định: 5).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42], help="Danh sách seed (vd: 42 hoặc 42 43 44).")
    parser.add_argument("--epochs", type=int, default=25, help="Số epoch huấn luyện (mặc định: 25).")
    parser.add_argument(
        "--shap-students",
        type=int,
        default=250,
        help="Số học sinh tính Exact Block-SHAP & SHAP_H (0 để bỏ qua).",
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=None,
        help="Giới hạn số học sinh lấy mẫu (mặc định theo cấu hình từng bộ, vd 5000 với bộ lớn).",
    )
    parser.add_argument("--csv", type=str, default=None, help="Đường dẫn tương đối tới file CSV nếu đặt tên/chỗ khác.")
    parser.add_argument("--out-dir", type=str, default=None, help="Thư mục xuất kết quả (mặc định: results/<dataset>/).")
    parser.add_argument("--eda-only", action="store_true", help="Chỉ đọc dữ liệu và vẽ 4 biểu đồ EDA rồi dừng.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Chế độ chạy thử nhanh (1 fold, 5 epoch để kịp bật XAI-M7 ở epoch 4, 1 seed, 64 HS SHAP).",
    )
    parser.add_argument("--bw", action="store_true", help="Xuất biểu đồ tông đen-trắng (dùng khi in ấn không màu).")
    parser.add_argument("--no-plots", action="store_true", help="Không vẽ biểu đồ PNG.")
    parser.add_argument("--no-save", action="store_true", help="Chỉ in kết quả ra terminal, không lưu JSON/Excel/CSV.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(args)
        return

    # Áp dụng chế độ chạy nhanh nếu người dùng truyền --quick (5 epoch để XAI-M7 chạy thật từ epoch 4)
    if args.quick:
        args.folds = 1
        args.epochs = 5
        args.seeds = [args.seeds[0]]
        if args.shap_students > 0:
            args.shap_students = min(args.shap_students, 64)

    for m in args.models:
        if m not in VALID_MODELS:
            raise ValueError(f"Mô hình '{m}' không hợp lệ. Chọn trong: {VALID_MODELS}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_cfg = Config.for_dataset(args.dataset, epochs=args.epochs, max_users=args.max_users)
    csv_path = resolve_csv_path(args.dataset, args.csv)

    rho_eff, extra_blocks, trap_cols = _scenario_trap_setup(args.scenario, args.rho)
    if "oracle_m3" in args.models and not trap_cols:
        raise ValueError(f"Kịch bản '{args.scenario}' không có cột bẫy nên không chạy được 'oracle_m3'.")

    # Thư mục lưu toàn bộ ảnh & bảng kết quả riêng của dataset này
    out_dir = Path(args.out_dir) if args.out_dir else (RESULTS_DIR / args.dataset)
    fig_dir = out_dir / "figures"

    # Bước 1: Đọc dữ liệu sạch 1 lần duy nhất & cập nhật danh sách khối đặc trưng thực có
    need_school = args.scenario in ("ood_school", "ood_behavior", "ood_school_tier")
    loaded = load_dataset(args.dataset, csv_path, base_cfg, include_school=need_school)
    cfg = base_cfg.with_feature_blocks(loaded.feature_blocks)
    if extra_blocks:
        cfg = cfg.with_extra_blocks(extra_blocks)

    st = loaded.stats
    print(
        f"=== AG-EDKT+ | dataset={args.dataset} | scenario={args.scenario} | device={device} ===\n"
        f"Source CSV     : {csv_path.name}\n"
        f"Dataset stats  : {st['eligible_users']:,} users | {st['real_skills']} skills (skill_num={st['skill_num']}) | "
        f"{st['eligible_rows']:,} interactions | acc={st['positive_rate']*100:.1f}%\n"
        f"Feature blocks ({len(cfg.feature_blocks)}): {', '.join(cfg.feature_blocks)}"
    )

    # Bước 2: Xuất 4 biểu đồ EDA khám phá các cột trong dataset
    if not args.no_plots:
        eda_paths = plot_dataset_eda(loaded, cfg, fig_dir, bw=args.bw)
        print(f"Saved {len(eda_paths)} EDA figures to: {fig_dir}")

    if args.eda_only:
        print("Finished --eda-only mode. Open figures/ to inspect feature distributions before training.")
        return

    # Bước 3: Chia fold & chạy tuần tự từng mô hình (xả VRAM sau mỗi model)
    folds = _build_folds(loaded, args.scenario, cfg, args.folds, seed=42)
    all_results: Dict[str, List[Dict[str, object]]] = {m: [] for m in args.models}
    input_dim: Optional[int] = None
    n_params: Optional[int] = None

    for seed in args.seeds:
        for fold_idx, (fold_name, tr_outer, te_users) in enumerate(folds):
            tr_in, val_u = train_test_split(tr_outer, test_size=cfg.val_ratio, random_state=seed + fold_idx + 17)
            tr_base, val_base, te_base, bdims = prepare_fold_data(
                loaded.df, tr_in, val_u, te_users, cfg, loaded.skill_num
            )
            if input_dim is None:
                input_dim = int(sum(bdims[b] for b in cfg.feature_blocks))

            trap_seed = 42 + fold_idx * 10
            if args.scenario == "step_trap":
                tr_r, val_id, val_sh, _, te_eval = make_step_trap_splits(
                    tr_base, val_base, te_base, float(rho_eff), seed=trap_seed
                )
            elif args.scenario == "persist_trap":
                tr_r, val_id, val_sh, _, te_eval = make_persist_trap_splits(
                    tr_base, val_base, te_base, rho=float(rho_eff), seed=trap_seed
                )
            elif args.scenario == "multi_trap":
                tr_r, val_id, val_sh, _, te_eval = make_multi_trap_splits(
                    tr_base, val_base, te_base, seed=trap_seed
                )
            elif args.scenario == "ood_school_tier":
                tr_r, val_id, val_sh, te_eval, _ = make_real_school_tier_splits(
                    tr_base, val_base, te_base, loaded.user_school, seed=trap_seed
                )
            else:
                tr_r, val_id, val_sh, te_eval = tr_base, val_base, None, te_base

            eval_loader = make_loader(te_eval, cfg.feature_blocks, cfg.eval_batch_size, shuffle=False, seed=seed)
            print(f"\n--- seed={seed} | {fold_name} (train={len(tr_r)}, val={len(val_id)}, test={len(te_eval)}) ---")

            for m_name in args.models:
                model, train_info = train_one_model(
                    m_name,
                    tr_r,
                    val_id,
                    val_sh,
                    cfg,
                    loaded.skill_num,
                    bdims,
                    device,
                    seed=seed + fold_idx,
                    trap_cols=trap_cols,
                )
                if n_params is None:
                    n_params = int(sum(p.numel() for p in model.parameters()))

                ev = evaluate_model(model, eval_loader, device)
                ped = compute_pedagogical_metrics(model, eval_loader, device)

                # Luôn tính Exact Block-SHAP & SHAP_H trên cả tập sạch (khi shap_students > 0)
                shap_h: Optional[float] = None
                shap_shares: Dict[str, Optional[float]] = {}
                bshap_trap: Optional[float] = None
                if args.shap_students > 0:
                    shap_res = compute_exact_block_shap(
                        model, eval_loader, device, max_students=args.shap_students, seed=seed
                    )
                    shap_h = _clean_float(shap_res["entropy_norm"])
                    shap_shares = {k: _clean_float(v) for k, v in shap_res["shares"].items()}
                    if trap_cols:
                        bshap_trap = _clean_float(sum(float(shap_res["shares"].get(tc, 0.0)) for tc in trap_cols))

                # Giải phóng model & xả VRAM ngay để mô hình kế tiếp không bị đầy bộ nhớ GPU
                del model
                _release_gpu_memory()

                last_det_p = train_info["epoch_logs"][-1]["det_p"] if train_info["epoch_logs"] else float("nan")
                rec = {
                    "seed": int(seed),
                    "fold": fold_name,
                    "best_epoch": int(train_info["best_epoch"]),
                    "test_auc": _clean_float(ev["auc"]),
                    "test_r2": _clean_float(ev["r2"]),
                    "test_rmse": _clean_float(ev["rmse"]),
                    "mono_viol": _clean_float(ped["mono_viol"]),
                    "waviness_l1": _clean_float(ped["waviness_l1"]),
                    "shap_h": shap_h,
                    "shap_shares": shap_shares,
                    "bshap_trap": bshap_trap,
                    "last_det_p": _clean_float(last_det_p),
                    "elapsed_sec": _clean_float(train_info["elapsed_sec"]),
                    "epoch_logs": _sanitize_epoch_logs(train_info["epoch_logs"]),
                }
                all_results[m_name].append(rec)

                sh_txt = f" | SHAP_H={shap_h:.4f}" if shap_h is not None else ""
                trap_txt = f" | bSHAP(trap)={bshap_trap:.3f}" if bshap_trap is not None else ""
                print(
                    f"  {m_name:15s} | AUC={ev['auc']:.4f} | R2={ev['r2']:.4f} | "
                    f"RMSE={ev['rmse']:.4f} | mono={ped['mono_viol']:.4f}{sh_txt}{trap_txt} | "
                    f"{train_info['elapsed_sec']:.1f}s"
                )

    # Bước 4: Tổng hợp mean ± std (thang chuẩn 0..1 khớp trực tiếp với Excel & biểu đồ)
    summary: Dict[str, Dict[str, object]] = {}
    print("\n=== RESULTS SUMMARY (mean ± std) ===")
    print(f"{'Model':16s} | {'AUC(N) ↑':15s} | {'R² ↑':15s} | {'RMSE ↓':15s} | {'mono_viol ↓':15s} | {'SHAP_H ↑':15s} | {'Time':7s}")
    print("-" * 112)

    def _fmt(m: Optional[float], s: Optional[float]) -> str:
        if m is None:
            return "—"
        return f"{m:.4f} ± {s:.4f}" if s is not None else f"{m:.4f}"

    for m_name in args.models:
        recs = all_results[m_name]
        auc_m, auc_s = _mean_std([r["test_auc"] for r in recs])
        r2_m, r2_s = _mean_std([r["test_r2"] for r in recs])
        rmse_m, rmse_s = _mean_std([r["test_rmse"] for r in recs])
        mv_m, mv_s = _mean_std([r["mono_viol"] for r in recs])
        w1_m, w1_s = _mean_std([r["waviness_l1"] for r in recs])
        sh_m, sh_s = _mean_std([r["shap_h"] for r in recs])
        tr_m, tr_s = _mean_std([r["bshap_trap"] for r in recs])
        tm_m, _ = _mean_std([r["elapsed_sec"] for r in recs])

        # Trung bình tỷ trọng Exact Block-SHAP trên từng khối đặc trưng
        shap_shares_mean: Dict[str, float] = {}
        for blk in cfg.feature_blocks:
            b_vals = [r["shap_shares"].get(blk) for r in recs if r.get("shap_shares")]
            bm, _ = _mean_std(b_vals)
            if bm is not None:
                shap_shares_mean[blk] = bm

        print(
            f"{m_name:16s} | {_fmt(auc_m, auc_s):15s} | {_fmt(r2_m, r2_s):15s} | "
            f"{_fmt(rmse_m, rmse_s):15s} | {_fmt(mv_m, mv_s):15s} | {_fmt(sh_m, sh_s):15s} | "
            f"{(f'{tm_m:.1f}s' if tm_m is not None else '—'):>7s}"
        )

        summary[m_name] = {
            "n_runs": len(recs),
            "test_auc_mean": _clean_float(auc_m),
            "test_auc_std": _clean_float(auc_s),
            "test_r2_mean": _clean_float(r2_m),
            "test_r2_std": _clean_float(r2_s),
            "test_rmse_mean": _clean_float(rmse_m),
            "test_rmse_std": _clean_float(rmse_s),
            "mono_viol_mean": _clean_float(mv_m),
            "mono_viol_std": _clean_float(mv_s),
            "waviness_l1_mean": _clean_float(w1_m),
            "waviness_l1_std": _clean_float(w1_s),
            "shap_h_mean": _clean_float(sh_m),
            "shap_h_std": _clean_float(sh_s),
            "bshap_trap_mean": _clean_float(tr_m),
            "bshap_trap_std": _clean_float(tr_s),
            "elapsed_sec_mean": _clean_float(tm_m),
            "shap_shares_mean": shap_shares_mean,
        }

    # Bước 5: Kiểm định thống kê ghép cặp theo fold (paired t-test + Holm-Bonferroni)
    paired_tests = compute_all_paired_tests(all_results, target_model="ag_edkt_plus")
    if paired_tests:
        print("\n=== PAIRED STATISTICAL TESTS (AG-EDKT+ vs Baselines) ===")
        for pt in paired_tests:
            d_str = f"{pt['delta_mean']:+.4f}" if pt["delta_mean"] is not None else "—"
            p_str = f"{pt['p_holm']:.4f}" if pt["p_holm"] is not None else "—"
            print(f"  {pt['comparison']:26s} | {pt['metric_label']:10s} | Δ={d_str} | p_holm={p_str} | {pt['verdict']}")

    dataset_info = {
        **loaded.stats,
        "csv_filename": csv_path.name,
        "feature_blocks": list(cfg.feature_blocks),
        "input_dim": input_dim,
        "n_params": n_params,
    }
    payload = {
        "dataset": args.dataset,
        "scenario": args.scenario,
        "rho": _clean_float(rho_eff),
        "seeds": args.seeds,
        "folds": args.folds,
        "epochs": args.epochs,
        "warmup_epochs": cfg.warmup_epochs,
        "dataset_info": dataset_info,
        "summary": summary,
        "paired_tests": paired_tests,
        "runs": all_results,
    }

    # Bước 6: Xuất 4 biểu đồ kết quả & XAI + lưu JSON / Excel riêng / CSV trong results/<dataset>/
    if not args.no_plots:
        res_paths = plot_experiment_results(payload, fig_dir, bw=args.bw)
        print(f"\nSaved {len(res_paths)} result & XAI figures to: {fig_dir}")

    if not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{args.dataset}_{args.scenario}"
        json_path = out_dir / f"{stem}.json"
        xlsx_path = out_dir / f"{stem}_report.xlsx"
        csv_out = out_dir / f"{stem}_summary.csv"

        json_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        export_experiment_excel_and_csv(payload, xlsx_path, csv_out)
        print(f"Saved reports to: {out_dir}")
        print(f"  - Standalone Excel (with Copy_To_Master): {xlsx_path.name}")
        print(f"  - Summary CSV                           : {csv_out.name}")
        print(f"  - Full JSON log                         : {json_path.name}")


if __name__ == "__main__":
    main()
