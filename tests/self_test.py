# tests/self_test.py
from typing import Dict
import torch
from sklearn.model_selection import train_test_split
from config import Config, resolve_csv_path
from data import load_assist09, load_oli2011, make_loader, prepare_fold_data
from evaluation.block_shap import compute_exact_block_shap
from models.edkt import EDKTModel
from models.m7 import XAIM7Augmentor
from scenarios.ood import get_behavioral_shift_split, get_cross_school_folds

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
    """Kiểm tra nhanh toàn bộ dữ liệu, số tham số, 0% mâu thuẫn XAI M7 & Exact Block-SHAP."""
    print("=== SELF-TEST: AG-EDKT+ (Standalone Package) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị chạy: {device}")

    # 1. Kiểm tra ASSISTments 2009
    p09 = resolve_csv_path("assist09", args.csv if args.dataset == "assist09" else None)
    df09, skill09, user_school = load_assist09(p09, include_school=True)
    counts09 = df09.groupby("user_id").size()
    users09 = counts09[counts09 >= 3].index.to_numpy()
    assert len(users09) == 3835, f"Kỳ vọng 3835 HS trên ASSIST09, nhận {len(users09)}"
    assert skill09 == 124, f"Kỳ vọng skill_num=124 trên ASSIST09, nhận {skill09}"
    school_folds = get_cross_school_folds(users09, user_school, n_splits=5)
    tr_b, te_b = get_behavioral_shift_split(df09, users09, user_school)
    print(f"[PASS] ASSIST09: {len(users09)} học sinh, skill_num={skill09}, "
          f"Cross-School={len(school_folds)} folds, Behavioral Shift={len(tr_b)}/{len(te_b)} HS.")

    # 2. Kiểm tra OLI Statics F2011
    p_oli = resolve_csv_path("oli2011", None)
    df_oli, skill_oli = load_oli2011(p_oli)
    counts_oli = df_oli.groupby("user_id").size()
    users_oli = counts_oli[counts_oli >= 3].index.to_numpy()
    assert len(users_oli) == 331, f"Kỳ vọng 331 HS trên OLI2011, nhận {len(users_oli)}"
    assert skill_oli == 81, f"Kỳ vọng skill_num=81 (80 kỹ năng thực) trên OLI2011, nhận {skill_oli}"
    print(f"[PASS] OLI2011 (validkc): {len(users_oli)} học sinh, skill_num={skill_oli} (80 kỹ năng thực).")

    # 3. Kiểm tra kiến trúc E-DKT (402,524 tham số), XAI M7 (0% mâu thuẫn, 0% rò padding) & Exact Block-SHAP
    cfg = Config.for_dataset("assist09")
    tr_u, te_u = train_test_split(users09, test_size=0.2, random_state=42)
    tr_r, _, te_r, bdims = prepare_fold_data(df09, tr_u, None, te_u, cfg, skill09)
    model = EDKTModel(skill09, cfg.feature_blocks, bdims, cfg.hidden_size, cfg.dropout, cfg.init_scale).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 399324, f"Kỳ vọng 399,324 tham số (clean, input_dim=266), nhận {n_params:,} (block_dims={bdims})"
    cfg_trap = cfg.with_extra_blocks({"n_rand": 2, "n_spur": 2})
    bdims_trap = {**bdims, "n_rand": 2, "n_spur": 2}
    model_trap = EDKTModel(skill09, cfg_trap.feature_blocks, bdims_trap, cfg.hidden_size, cfg.dropout, cfg.init_scale)
    n_params_trap = sum(p.numel() for p in model_trap.parameters())
    assert n_params_trap == 402524, f"Kỳ vọng 402,524 tham số (step_trap, input_dim=270), nhận {n_params_trap:,}"
    print(f"[PASS] EDKTModel: {n_params:,} tham số (sạch, dim=266) | {n_params_trap:,} tham số (step_trap, dim=270).")

    loader = make_loader(tr_r, cfg.feature_blocks, batch_size=30, shuffle=False, seed=42)
    raw_batch = next(iter(loader))
    from data import move_batch_to_device
    b_dev = move_batch_to_device(raw_batch, device, bdims)

    # Kiểm tra M7 sau warmup
    aug = XAIM7Augmentor("m7", p_perturb=0.5, tau=0.0, warmup_epochs=3)
    aug_batch, stats = aug.augment_batch(model, b_dev, epoch=4)
    n_bad_cross = _check_cross_block_consistency(aug_batch, skill09, bdims)
    n_bad_pad = _check_padding_zero(aug_batch)
    assert n_bad_cross == 0, f"Phát hiện {n_bad_cross} mâu thuẫn liên khối sau khi M7 tráo!"
    assert n_bad_pad == 0, f"Phát hiện {n_bad_pad} vị trí padding khác 0!"
    print(f"[PASS] XAI M7: tráo {stats['intervened']}/{stats['total_students']} HS, "
          f"0 mâu thuẫn liên khối, 0 rò padding.")

    # Kiểm tra Exact Block-SHAP local accuracy
    shap_res = compute_exact_block_shap(model, loader, device, max_students=32, seed=42)
    assert shap_res["max_local_accuracy_err"] < 1e-5, (
        f"Sai số Exact Block-SHAP quá lớn: {shap_res['max_local_accuracy_err']}"
    )
    print(f"[PASS] Exact Block-SHAP: max_local_accuracy_err={shap_res['max_local_accuracy_err']:.2e}.")
    print("=== TẤT CẢ SELF-TEST ĐỀU ĐẠT ===")
