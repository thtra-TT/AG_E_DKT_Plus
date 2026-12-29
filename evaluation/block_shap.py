# evaluation/block_shap.py
# Kiểm toán giải thích XAI độc lập bằng Exact Block-SHAP trên toàn bộ 2^K tập con khối đặc trưng.
# Ngoài tỷ trọng từng khối (`shares`), trả về thêm `entropy` và `entropy_norm` (chính là cột SHAP_H ∈ [0, 1]).

import math
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from data import move_batch_to_device
from models.edkt import EDKTModel


def _shuffle_baseline_blocks(
    blocks: Dict[str, torch.Tensor],
    mask: torch.Tensor,
    gen: torch.Generator,
) -> Dict[str, torch.Tensor]:
    """Tạo nền tham chiếu bằng cách xáo trộn các token hợp lệ (vị trí padding giữ bằng 0)."""
    base = {}
    for k, orig in blocks.items():
        valid = orig[mask]
        out = torch.zeros_like(orig)
        if valid.size(0) > 1:
            perm = torch.randperm(valid.size(0), generator=gen, device=mask.device)
            out[mask] = valid[perm]
        else:
            out[mask] = valid
        base[k] = out
    return base


def compute_exact_block_shap(
    model: EDKTModel,
    loader: DataLoader,
    device: torch.device,
    max_students: int = 250,
    seed: int = 42,
) -> Dict[str, object]:
    """Tính Exact Block-SHAP chính xác trên cả 2^K tổ hợp khối đặc trưng (không gian xác suất).

    Trả về:
      - students              : số học sinh đã đánh giá
      - max_local_accuracy_err: sai số tối đa của đẳng thức sum(phi_j) == f(full) - f(empty)
      - shares                : tỷ trọng đóng góp của từng khối (tổng = 1.0)
      - entropy               : entropy Shannon H = -sum(p_k * ln(p_k))
      - entropy_norm          : SHAP_H chuẩn hóa = H / ln(K) ∈ [0, 1] (so được giữa các dataset khác số khối)
    """
    model.eval()
    block_names = list(model.feature_blocks)
    num_blocks = len(block_names)
    fact = [math.factorial(i) for i in range(num_blocks + 1)]
    gen = torch.Generator(device=device).manual_seed(seed)

    abs_phi_sums = {k: 0.0 for k in block_names}
    total_tokens = 0
    seen_students = 0
    max_local_err = 0.0

    with torch.no_grad():
        for batch in loader:
            b_dev = move_batch_to_device(batch, device, model.block_dims)
            bsz = int(b_dev["lengths"].numel())
            if seen_students + bsz > max_students and seen_students > 0:
                break
            seen_students += bsz

            mask = b_dev["mask"]
            total_tokens += int(mask.sum().item())
            b_base = _shuffle_baseline_blocks(b_dev["blocks"], mask, gen)

            # Đánh giá tất cả 2^K tập con khối đặc trưng
            coalition_out: List[torch.Tensor] = []
            for bitmask in range(1 << num_blocks):
                blocks_s = {
                    block_names[j]: (
                        b_dev["blocks"][block_names[j]] if (bitmask >> j) & 1 else b_base[block_names[j]]
                    )
                    for j in range(num_blocks)
                }
                logits = model(blocks_s, b_dev["lengths"], use_packed=True)
                v_logits = model.extract_target_logits(logits, b_dev["target_skill"], mask)
                coalition_out.append(torch.sigmoid(v_logits))

            phi_sum = torch.zeros_like(coalition_out[0])
            for j, name in enumerate(block_names):
                phi_j = torch.zeros_like(coalition_out[0])
                for s_mask in range(1 << num_blocks):
                    if (s_mask >> j) & 1:
                        continue
                    s_size = s_mask.bit_count()
                    w = (fact[s_size] * fact[num_blocks - s_size - 1]) / fact[num_blocks]
                    phi_j += w * (coalition_out[s_mask | (1 << j)] - coalition_out[s_mask])
                abs_phi_sums[name] += float(phi_j.abs().sum().item())
                phi_sum += phi_j

            # Kiểm chứng local accuracy: sum(phi_j) phải khớp f(full) - f(empty)
            err = float((phi_sum - (coalition_out[(1 << num_blocks) - 1] - coalition_out[0])).abs().max().item())
            if err > max_local_err:
                max_local_err = err

            if seen_students >= max_students:
                break

    mean_abs = {k: abs_phi_sums[k] / max(total_tokens, 1) for k in block_names}
    total_abs = sum(mean_abs.values())
    shares = {k: (mean_abs[k] / total_abs if total_abs > 0 else 0.0) for k in block_names}

    # Tính SHAP_H chuẩn hóa: H / ln(K) ∈ [0, 1]
    entropy = 0.0
    for p in shares.values():
        if p > 1e-12:
            entropy -= p * math.log(p)
    max_ent = math.log(num_blocks) if num_blocks > 1 else 1.0
    entropy_norm = entropy / max_ent if max_ent > 0 else 0.0

    return {
        "students": seen_students,
        "max_local_accuracy_err": max_local_err,
        "shares": shares,
        "entropy": float(entropy),
        "entropy_norm": float(entropy_norm),
    }
