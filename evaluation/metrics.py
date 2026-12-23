# evaluation/metrics.py
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from sklearn import metrics
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader
from data import move_batch_to_device
from models.edkt import EDKTModel

def compute_auc_rmse_r2(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float, float]:
    """Tính (AUC, RMSE, R2), an toàn với tập chỉ có 1 lớp nhãn."""
    if len(y_true) == 0:
        return float("nan"), float("nan"), float("nan")
    rmse = float(np.sqrt(mean_squared_error(y_true, y_prob)))
    if len(np.unique(y_true)) < 2:
        return float("nan"), rmse, float("nan")
    fpr, tpr, _ = metrics.roc_curve(y_true, y_prob, pos_label=1)
    auc = float(metrics.auc(fpr, tpr))
    r2 = float(r2_score(y_true, y_prob))
    return auc, rmse, r2


def evaluate_model(
    model: EDKTModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Chạy đánh giá (eval + no_grad) trả về loss, auc, rmse, r2."""
    model.eval()
    total_bce = 0.0
    total_tok = 0
    preds, targets = [], []

    with torch.no_grad():
        for batch in loader:
            b_dev = move_batch_to_device(batch, device, model.block_dims)
            logits = model(b_dev["blocks"], b_dev["lengths"], use_packed=True)
            mask = b_dev["mask"]
            v_logits = model.extract_target_logits(logits, b_dev["target_skill"], mask)
            v_targets = b_dev["target_correct"][mask]
            bce = F.binary_cross_entropy_with_logits(v_logits, v_targets, reduction="mean")
            n_tok = int(v_targets.numel())
            total_bce += float(bce.item()) * n_tok
            total_tok += n_tok
            preds.append(torch.sigmoid(v_logits).cpu().numpy())
            targets.append(v_targets.cpu().numpy())

    y_true = np.concatenate(targets, axis=0)
    y_prob = np.concatenate(preds, axis=0)
    auc, rmse, r2 = compute_auc_rmse_r2(y_true, y_prob)
    return {"loss": total_bce / max(total_tok, 1), "auc": auc, "rmse": rmse, "r2": r2}


def compute_pedagogical_metrics(
    model: EDKTModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Tính độ dao động (waviness_l1, waviness_l2) và tỷ lệ lỗi ngược đơn điệu (mono_viol)."""
    model.eval()
    w1_sum, w2_sum, w_cnt = 0.0, 0.0, 0
    pos_viol, pos_tot = 0, 0
    neg_viol, neg_tot = 0, 0

    with torch.no_grad():
        for batch in loader:
            b_dev = move_batch_to_device(batch, device, model.block_dims)
            mask = b_dev["mask"]
            probs = torch.sigmoid(model(b_dev["blocks"], b_dev["lengths"], use_packed=True))
            valid_pair = mask[:, :-1] & mask[:, 1:]
            if not torch.any(valid_pair):
                continue

            diff = (probs[:, 1:, :] - probs[:, :-1, :])[valid_pair]
            w1_sum += float(diff.abs().sum().item())
            w2_sum += float((diff**2).sum().item())
            w_cnt += int(diff.numel())

            # Tại bước t >= 1, học sinh vừa làm kỹ năng prev_skill[t] với kết quả target_correct[t-1]
            cur_skill = b_dev["prev_skill"][:, 1:]
            cur_correct = b_dev["target_correct"][:, :-1]
            p_before = torch.gather(probs[:, :-1, :], -1, cur_skill.unsqueeze(-1)).squeeze(-1)
            p_after = torch.gather(probs[:, 1:, :], -1, cur_skill.unsqueeze(-1)).squeeze(-1)

            c_pos = valid_pair & (cur_correct > 0.5)
            c_neg = valid_pair & (cur_correct < 0.5)
            pos_tot += int(c_pos.sum().item())
            neg_tot += int(c_neg.sum().item())
            pos_viol += int((p_after[c_pos] < p_before[c_pos]).sum().item())
            neg_viol += int((p_after[c_neg] > p_before[c_neg]).sum().item())

    return {
        "waviness_l1": w1_sum / max(w_cnt, 1),
        "waviness_l2": w2_sum / max(w_cnt, 1),
        "mono_viol": (pos_viol + neg_viol) / max(pos_tot + neg_tot, 1),
        "mono_viol_pos": pos_viol / max(pos_tot, 1),
        "mono_viol_neg": neg_viol / max(neg_tot, 1),
    }
