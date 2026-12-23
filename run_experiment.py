# CLI chạy thực nghiệm AG-EDKT+ (E-DKT + DKT+ + M7) trên mọi dataset & kịch bản bẫy.
# Ví dụ:
#   python run_experiment.py --self-test
#   python run_experiment.py --dataset assist09 --scenario step_trap --rho 0.80 --folds 1
#   python run_experiment.py --dataset assist09 --scenario persist_trap --folds 5 --seeds 42 43 44
#   python run_experiment.py --dataset oli2011 --scenario step_trap --rho 0.95 --folds 5

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import KFold, train_test_split

from config import Config, resolve_csv_path
from data import load_assist09, load_oli2011, make_loader, prepare_fold_data
from evaluation.block_shap import compute_exact_block_shap
from evaluation.metrics import compute_pedagogical_metrics, evaluate_model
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

SCENARIOS = (
    "clean",
    "step_trap",
    "persist_trap",
    "multi_trap",
    "ood_school",
    "ood_behavior",
    "ood_school_tier",
)

def _clean_float(x: float):
    """Chuyển NaN/Inf thành None để xuất JSON chuẩn RFC-8259 (allow_nan=False)."""
    if x is None:
        return None
    val = float(x)
    return val if math.isfinite(val) else None


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def _build_folds_for_scenario(
    dataset: str,
    scenario: str,
    csv_path: Path,
    cfg: Config,
    n_folds: int,
    seed: int,
):
    """Chuẩn bị danh sách (fold_name, train_users, test_users, raw_df, skill_num, user_school)."""
    user_school = None
    if dataset == "assist09":
        need_school = scenario in ("ood_school", "ood_behavior", "ood_school_tier")
        if need_school:
            raw_df, skill_num, user_school = load_assist09(csv_path, cfg.time_threshold, include_school=True)
        else:
            raw_df, skill_num = load_assist09(csv_path, cfg.time_threshold, include_school=False)
    else:
        if scenario in ("ood_school", "ood_behavior", "ood_school_tier"):
            raise ValueError(f"Kịch bản '{scenario}' chỉ áp dụng cho dataset 'assist09' (có cột school_id).")
        raw_df, skill_num = load_oli2011(csv_path, time_cap=cfg.time_threshold)

    counts = raw_df.groupby("user_id").size()
    eligible_users = counts[counts >= cfg.min_user_records].index.to_numpy()

    if scenario == "ood_school":
        folds = [(f"fold{i}", tr, te) for i, (tr, te) in enumerate(get_cross_school_folds(eligible_users, user_school, 5))]
    elif scenario == "ood_behavior":
        tr_u, te_u = get_behavioral_shift_split(raw_df, eligible_users, user_school)
        folds = [("behavior_shift", tr_u, te_u)]
    elif scenario == "ood_school_tier":
        tr_u, te_u = get_cross_school_folds(eligible_users, user_school, 4)[0]
        folds = [("school_tier", tr_u, te_u)]
    else:
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        folds = [(f"fold{i}", eligible_users[tr_i], eligible_users[te_i]) for i, (tr_i, te_i) in enumerate(kf.split(eligible_users))]

    return folds[:n_folds], raw_df, skill_num, user_school


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy thực nghiệm AG-EDKT+ (E-DKT + DKT+ + M7).")
    parser.add_argument("--self-test", action="store_true", help="Chạy kiểm tra tự động toàn bộ mã nguồn.")
    parser.add_argument("--dataset", choices=("assist09", "oli2011"), default="assist09")
    parser.add_argument("--scenario", choices=SCENARIOS, default="step_trap")
    parser.add_argument("--rho", type=float, default=None, help="Độ mạnh bẫy (mặc định: 0.80 cho step_trap, 0.90 cho persist_trap).")
    parser.add_argument("--models", nargs="+", default=["edkt", "dkt_plus", "m7_random_dktp", "ag_edkt_plus"])
    parser.add_argument("--folds", type=int, default=5, help="Số fold chạy (1..5).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42], help="Danh sách seed (vd: 42 43 44).")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--shap-students", type=int, default=250, help="Số học sinh đánh giá Exact Block-SHAP (0 để bỏ qua).")
    parser.add_argument("--csv", type=str, default=None, help="Đường dẫn file CSV tùy chỉnh nếu để nơi khác.")
    parser.add_argument("--out", type=str, default=None, help="Đường dẫn lưu JSON kết quả.")
    parser.add_argument("--no-save", action="store_true", help="Chỉ in kết quả, không lưu file JSON.")
    args = parser.parse_args()

    if args.self_test:
        run_self_test(args)
        return

    for m in args.models:
        if m not in VALID_MODELS:
            raise ValueError(f"Mô hình '{m}' không hợp lệ. Chọn trong: {VALID_MODELS}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_cfg = Config.for_dataset(args.dataset, epochs=args.epochs)
    csv_path = resolve_csv_path(args.dataset, args.csv)

    # Xác định các cột bẫy, rho mặc định & extra_blocks tương ứng với từng kịch bản
    rho_eff = args.rho
    if rho_eff is None:
        rho_eff = 0.90 if args.scenario == "persist_trap" else 0.80

    trap_cols: Tuple[str, ...] = ()
    extra_blocks: Dict[str, int] = {}
    if args.scenario == "step_trap":
        extra_blocks, trap_cols = {"n_rand": 2, "n_spur": 2}, ("n_spur",)
    elif args.scenario == "persist_trap":
        extra_blocks, trap_cols = {"n_rand": 2, "n_persist": 4}, ("n_persist",)
    elif args.scenario == "multi_trap":
        extra_blocks, trap_cols = {"n_rand": 2, "n_spur1": 2, "n_spur2": 2}, ("n_spur1", "n_spur2")
    elif args.scenario == "ood_school_tier":
        extra_blocks, trap_cols = {"school_tier": 5}, ("school_tier",)

    cfg = base_cfg.with_extra_blocks(extra_blocks) if extra_blocks else base_cfg
    if "oracle_m3" in args.models and not trap_cols:
        raise ValueError(f"Kịch bản '{args.scenario}' không có cột bẫy nên không chạy được 'oracle_m3'.")

    # Đọc và làm sạch CSV đúng 1 lần duy nhất (tái sử dụng cho tất cả seeds)
    folds, raw_df, skill_num, user_school = _build_folds_for_scenario(
        args.dataset, args.scenario, csv_path, cfg, args.folds, seed=42
    )

    print(f"=== AG-EDKT+ | dataset={args.dataset} | scenario={args.scenario} | rho={rho_eff} | device={device} ===")
    all_results: Dict[str, List[Dict[str, object]]] = {m: [] for m in args.models}

    for seed in args.seeds:
        for fold_idx, (fold_name, tr_outer, te_users) in enumerate(folds):
            tr_in, val_u = train_test_split(tr_outer, test_size=cfg.val_ratio, random_state=seed + fold_idx + 17)
            tr_base, val_base, te_base, bdims = prepare_fold_data(raw_df, tr_in, val_u, te_users, cfg, skill_num)

            trap_seed = 42 + fold_idx * 10
            if args.scenario == "step_trap":
                tr_r, val_id, val_sh, te_id, te_eval = make_step_trap_splits(tr_base, val_base, te_base, rho_eff, seed=trap_seed)
            elif args.scenario == "persist_trap":
                tr_r, val_id, val_sh, te_id, te_eval = make_persist_trap_splits(tr_base, val_base, te_base, rho=rho_eff, seed=trap_seed)
            elif args.scenario == "multi_trap":
                tr_r, val_id, val_sh, te_id, te_eval = make_multi_trap_splits(tr_base, val_base, te_base, seed=trap_seed)
            elif args.scenario == "ood_school_tier":
                tr_r, val_id, val_sh, te_eval, _ = make_real_school_tier_splits(tr_base, val_base, te_base, user_school, seed=trap_seed)
                te_id = None
            else:
                tr_r, val_id, val_sh, te_id, te_eval = tr_base, val_base, None, None, te_base

            eval_loader = make_loader(te_eval, cfg.feature_blocks, cfg.eval_batch_size, shuffle=False, seed=seed)
            print(f"\n--- seed={seed} | {fold_name} (train={len(tr_r)}, val={len(val_id)}, test={len(te_eval)}) ---")

            for m_name in args.models:
                model, train_info = train_one_model(
                    m_name, tr_r, val_id, val_sh, cfg, skill_num, bdims, device, seed=seed + fold_idx, trap_cols=trap_cols
                )
                ev = evaluate_model(model, eval_loader, device)
                ped = compute_pedagogical_metrics(model, eval_loader, device)

                bshap_trap = float("nan")
                if trap_cols and args.shap_students > 0:
                    shap_res = compute_exact_block_shap(model, eval_loader, device, max_students=args.shap_students, seed=seed)
                    bshap_trap = sum(float(shap_res["shares"].get(tc, 0.0)) for tc in trap_cols)

                last_det_p = train_info["epoch_logs"][-1]["det_p"] if train_info["epoch_logs"] else float("nan")
                rec = {
                    "seed": seed,
                    "fold": fold_name,
                    "best_epoch": train_info["best_epoch"],
                    "test_auc": _clean_float(ev["auc"]),
                    "test_rmse": _clean_float(ev["rmse"]),
                    "test_r2": _clean_float(ev["r2"]),
                    "bshap_trap": _clean_float(bshap_trap),
                    "mono_viol": _clean_float(ped["mono_viol"]),
                    "waviness_l1": _clean_float(ped["waviness_l1"]),
                    "last_det_p": _clean_float(last_det_p),
                    "elapsed_sec": _clean_float(train_info["elapsed_sec"]),
                }
                all_results[m_name].append(rec)
                trap_txt = f" | bSHAP(trap)={bshap_trap:.3f}" if not math.isnan(bshap_trap) else ""
                det_txt = f" | detP={last_det_p*100:.1f}%" if not math.isnan(last_det_p) else ""
                print(
                    f"  {m_name:15s} | AUC={ev['auc']*100:5.2f}%{trap_txt} | "
                    f"mono={ped['mono_viol']*100:5.2f}%{det_txt} | {train_info['elapsed_sec']:.1f}s"
                )

    print("\n=== TỔNG HỢP KẾT QUẢ (mean ± std) ===")
    print(f"{'Mô hình':16s} | {'Test AUC (%)':14s} | {'bSHAP(trap)':13s} | {'mono_viol (%)':14s} | {'Thời gian':9s}")
    print("-" * 76)
    summary = {}
    for m_name in args.models:
        recs = all_results[m_name]
        auc_m, auc_s = _mean_std([r["test_auc"] * 100.0 if r["test_auc"] is not None else float("nan") for r in recs])
        sh_m, sh_s = _mean_std([r["bshap_trap"] for r in recs])
        mv_m, mv_s = _mean_std([r["mono_viol"] * 100.0 if r["mono_viol"] is not None else float("nan") for r in recs])
        tm_m, _ = _mean_std([r["elapsed_sec"] for r in recs])
        sh_str = f"{sh_m:.3f} ± {sh_s:.3f}" if not math.isnan(sh_m) else "—"
        print(f"{m_name:16s} | {auc_m:5.2f} ± {auc_s:4.2f}%  | {sh_str:13s} | {mv_m:5.2f} ± {mv_s:4.2f}%  | {tm_m:6.1f}s")
        summary[m_name] = {
            "n_runs": len(recs),
            "test_auc_mean": _clean_float(auc_m),
            "test_auc_std": _clean_float(auc_s),
            "bshap_trap_mean": _clean_float(sh_m),
            "bshap_trap_std": _clean_float(sh_s),
            "mono_viol_mean": _clean_float(mv_m),
            "mono_viol_std": _clean_float(mv_s),
            "elapsed_sec_mean": _clean_float(tm_m),
        }

    if not args.no_save:
        out_path = (
            Path(args.out)
            if args.out
            else Path(__file__).resolve().parent / "results" / f"{args.dataset}_{args.scenario}.json"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": args.dataset,
            "scenario": args.scenario,
            "rho": _clean_float(rho_eff),
            "seeds": args.seeds,
            "folds": args.folds,
            "epochs": args.epochs,
            "summary": summary,
            "runs": all_results,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"\nĐã lưu kết quả tại: {out_path}")


if __name__ == "__main__":
    main()
