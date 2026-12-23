# data/batching.py
from functools import partial
from typing import Dict, List, Sequence
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

# ---------------------------------------------------------------------------
# 3. DATASET, BUCKET SAMPLER VÀ MÃ HÓA ONE-HOT TRÊN GPU
# ---------------------------------------------------------------------------

class KTDataset(Dataset):
    def __init__(self, records: List[Dict[str, object]]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return self.records[idx]


class BucketBatchSampler(Sampler[List[int]]):
    """Gom các học sinh có độ dài chuỗi gần giống nhau vào cùng batch để giảm padding."""

    def __init__(self, lengths: Sequence[int], batch_size: int, shuffle: bool = True, seed: int = 42):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        n = len(self.lengths)
        if self.shuffle:
            noisy = self.lengths * self.rng.uniform(0.95, 1.05, size=n)
            order = np.argsort(noisy, kind="mergesort")
        else:
            order = np.argsort(self.lengths, kind="mergesort")

        batches = [order[i : i + self.batch_size].tolist() for i in range(0, n, self.batch_size)]
        if self.shuffle:
            perm = self.rng.permutation(len(batches))
            batches = [batches[i] for i in perm]
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def collate_ids(batch: List[Dict[str, object]], feature_blocks: Sequence[str]) -> Dict[str, object]:
    """Pad các chuỗi trong batch về max_len, giữ nguyên mã số nguyên để chuyển one-hot trên GPU."""
    bsz = len(batch)
    lengths = torch.tensor([r["length"] for r in batch], dtype=torch.long)
    max_len = int(lengths.max().item())

    mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    target_skill = torch.zeros((bsz, max_len), dtype=torch.long)
    prev_skill = torch.zeros((bsz, max_len), dtype=torch.long)
    target_correct = torch.zeros((bsz, max_len), dtype=torch.float32)
    int_blocks = {name: torch.zeros((bsz, max_len), dtype=torch.long) for name in feature_blocks}

    for i, rec in enumerate(batch):
        seq_len = int(rec["length"])
        mask[i, :seq_len] = True
        target_skill[i, :seq_len] = torch.from_numpy(rec["target_skill"])
        prev_skill[i, :seq_len] = torch.from_numpy(rec["prev_skill"])
        target_correct[i, :seq_len] = torch.from_numpy(rec["target_correct"])
        for name in feature_blocks:
            int_blocks[name][i, :seq_len] = torch.from_numpy(rec["blocks"][name])

    return {
        "int_blocks": int_blocks,
        "lengths": lengths,
        "target_skill": target_skill,
        "prev_skill": prev_skill,
        "target_correct": target_correct,
        "mask": mask,
    }


def make_loader(
    records: List[Dict[str, object]],
    feature_blocks: Sequence[str],
    batch_size: int,
    shuffle: bool = True,
    seed: int = 42,
) -> DataLoader:
    sampler = BucketBatchSampler(
        lengths=[int(r["length"]) for r in records],
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
    )
    return DataLoader(
        KTDataset(records),
        batch_sampler=sampler,
        collate_fn=partial(collate_ids, feature_blocks=feature_blocks),
    )


def move_batch_to_device(
    batch: Dict[str, object],
    device: torch.device,
    block_dims: Dict[str, int],
) -> Dict[str, object]:
    """Đẩy batch lên GPU/CPU và mã hóa one-hot float32 (nhân mask để vị trí padding = 0)."""
    mask = batch["mask"].to(device)
    if "int_blocks" in batch:
        mask_f = mask.unsqueeze(-1).to(torch.float32)
        blocks = {
            k: F.one_hot(v.to(device), num_classes=block_dims[k]).to(torch.float32) * mask_f
            for k, v in batch["int_blocks"].items()
        }
    else:
        blocks = {k: v.to(device) for k, v in batch["blocks"].items()}
    return {
        "blocks": blocks,
        "lengths": batch["lengths"].to(device),
        "target_skill": batch["target_skill"].to(device),
        "prev_skill": batch["prev_skill"].to(device),
        "target_correct": batch["target_correct"].to(device),
        "mask": mask,
    }
