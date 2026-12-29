# Cấu hình chung cho dự án AG-EDKT+ (E-DKT + DKT+ + XAI-M7).
# Mọi đường dẫn trong file này đều là đường dẫn tương đối tính từ thư mục gốc dự án
# nên bất kỳ thành viên nào pull về chạy trên máy khác đều không phải sửa ổ đĩa.

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# Gốc dự án (tự nhận đúng thư mục chứa file config.py trên mọi máy)
PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
RAW_DATA_DIR = DATASETS_DIR / "raw"
PROCESSED_DATA_DIR = DATASETS_DIR / "processed"
CACHE_DATA_DIR = DATASETS_DIR / "cache"
RESULTS_DIR = PROJECT_ROOT / "results"

# Tên file gợi ý (đường dẫn tương đối bên trong datasets/raw/<dataset>/).
# Nếu bạn bỏ file CSV/TXT vào đúng thư mục datasets/raw/<dataset>/ mà đặt tên khác,
# hàm resolve_csv_path() cũng tự nhận nếu thư mục đó chỉ có 1 file dữ liệu duy nhất.
DATASET_RAW_FILES: Dict[str, Tuple[str, ...]] = {
    "assist09": (
        "skill_builder_data_corrected.csv",
        "2009_skill_builder_data_corrected(ASSIST_2009).csv",
    ),
    "oli2011": (
        "AllData_transaction_2011F.csv",
    ),
    "assist17": (
        "anonymized_full_release_competition_dataset.csv",
        "anonymized_full_release_competition_dataset(ASSIST_2017).csv",
    ),
}

# Đường dẫn dự phòng tương đối ở thư mục ../Dataset/ (chỉ dùng khi chưa kịp copy vào datasets/raw/)
LEGACY_DATASET_FALLBACKS: Dict[str, Tuple[Path, ...]] = {
    "assist09": (
        Path("Dataset") / "2009_skill_builder_data_corrected(ASSIST_2009).csv",
        Path("Dataset") / "skill_builder_data_corrected.csv",
    ),
    "oli2011": (
        Path("Dataset") / "OLI_2011F" / "AllData_transaction_2011F.csv",
        Path("Dataset") / "AllData_transaction_2011F.csv",
    ),
    "assist17": (
        Path("Dataset") / "anonymized_full_release_competition_dataset(ASSIST_2017).csv",
        Path("Dataset") / "anonymized_full_release_competition_dataset.csv",
    ),
}

# 5 khối đặc trưng giàu mặc định của E-DKT (bỏ Autoencoder đóng băng vì đã kiểm chứng không tăng AUC)
DEFAULT_FEATURE_BLOCKS: Tuple[str, ...] = (
    "skill_correct",
    "time_correct",
    "time_level",
    "first_action",
    "attempt_level",
)


def resolve_csv_path(dataset: str, custom_csv: Optional[str] = None) -> Path:
    """Tìm file dữ liệu theo đường dẫn tương đối, thân thiện với nhiều máy khác nhau.

    Thứ tự tìm kiếm:
      1. Nếu có --csv: kiểm tra trực tiếp -> kiểm tra từ gốc dự án -> kiểm tra trong datasets/raw/<dataset>/
      2. Tìm đúng file chuẩn trong datasets/raw/<dataset>/
      3. Nếu datasets/raw/<dataset>/ chỉ có đúng 1 file .csv/.txt/.tsv thì tự chọn luôn file đó
      4. Dự phòng tìm ở ../Dataset/ (tránh lỗi nếu bạn đang để data ở thư mục Dataset cùng cấp)
    """
    raw_folder = RAW_DATA_DIR / dataset

    # 1. Người dùng chỉ định rõ --csv
    if custom_csv:
        user_p = Path(custom_csv).expanduser()
        candidates = [
            user_p,
            PROJECT_ROOT / user_p,
            raw_folder / user_p,
            RAW_DATA_DIR / user_p,
            PROJECT_ROOT.parent / "Dataset" / user_p,
        ]
        for cand in candidates:
            if cand.is_file():
                return cand.resolve()
        tried = "\n  - ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"Không tìm thấy file đã truyền ở --csv='{custom_csv}'. Đã thử:\n  - {tried}"
        )

    # 2. Tìm theo danh sách tên file chuẩn trong datasets/raw/<dataset>/
    tried_paths: List[Path] = []
    for fname in DATASET_RAW_FILES.get(dataset, ()):
        cand = raw_folder / fname
        tried_paths.append(cand)
        if cand.is_file():
            return cand.resolve()

    # 3. Nếu người dùng để tên file khác nhưng trong datasets/raw/<dataset>/ chỉ có 1 file dữ liệu duy nhất
    if raw_folder.is_dir():
        data_files = sorted(
            p for p in raw_folder.iterdir()
            if p.is_file() and p.suffix.lower() in (".csv", ".txt", ".tsv")
        )
        if len(data_files) == 1:
            return data_files[0].resolve()

    # 4. Dự phòng ở ../Dataset/ (cùng cấp thư mục dự án)
    for rel in LEGACY_DATASET_FALLBACKS.get(dataset, ()):
        for base in (PROJECT_ROOT, PROJECT_ROOT.parent):
            cand = base / rel
            tried_paths.append(cand)
            if cand.is_file():
                return cand.resolve()

    tried_txt = "\n  - ".join(str(p) for p in tried_paths) if tried_paths else str(raw_folder)
    raise FileNotFoundError(
        f"Không tìm thấy file dữ liệu cho dataset '{dataset}'.\n"
        f"Hãy đặt file CSV vào thư mục: {raw_folder}\n"
        f"hoặc chạy kèm --csv <đường_dẫn_tương_đối_tới_file>.\n"
        f"Các đường dẫn đã kiểm tra:\n  - {tried_txt}"
    )


@dataclass
class Config:
    """Siêu tham số thống nhất toàn nhóm cho dữ liệu, E-DKT, DKT+, XAI-M7 và Oracle M3."""

    # Dữ liệu & tiền xử lý (phần khung thống nhất toàn nhóm)
    dataset: str = "assist09"
    feature_blocks: Tuple[str, ...] = DEFAULT_FEATURE_BLOCKS
    extra_blocks: Dict[str, int] = field(default_factory=dict)
    min_user_records: int = 3
    max_seq_len: Optional[int] = None
    max_users: Optional[int] = None
    sample_seed: int = 42
    time_threshold: int = 400
    time_boundaries: Tuple[float, float, float] = (-0.8, -0.6, 0.0)
    val_ratio: float = 0.15

    # Kiến trúc & tối ưu E-DKT (cố định toàn nhóm)
    hidden_size: int = 200
    dropout: float = 0.4
    init_scale: float = 0.05
    batch_size: int = 30
    eval_batch_size: int = 32
    epochs: int = 25
    lr: float = 1e-3
    max_grad_norm: float = 4.0

    # Siêu tham số DKT+ chuẩn bài báo Yeung & Yeung (ACM L@S 2018)
    lambda_r: float = 0.1
    lambda_w1: float = 0.003
    lambda_w2: float = 3.0

    # Siêu tham số XAI-M7 (hoán đổi đồng bộ theo độ nhạy từng biến)
    p_perturb: float = 0.5
    tau: float = 0.0
    warmup_epochs: int = 3

    # Siêu tham số mốc trần Oracle M3 (chỉ dùng khi test bẫy có nhãn cột bẫy)
    lambda_m3: float = 50.0

    @classmethod
    def for_dataset(
        cls,
        dataset: str = "assist09",
        epochs: int = 25,
        max_users: Optional[int] = None,
    ) -> "Config":
        """Trả về cấu hình mặc định theo tên dataset.

        Khi thêm dataset mới, bạn có thể khai báo nhánh mới ngay tại đây
        (hoặc dùng cấu hình mặc định với 5,000 học sinh cho bộ dữ liệu lớn).
        """
        if dataset == "assist09":
            return cls(
                dataset="assist09",
                feature_blocks=DEFAULT_FEATURE_BLOCKS,
                max_seq_len=None,
                max_users=max_users,
                time_threshold=400,
                time_boundaries=(-0.8, -0.6, 0.0),
                batch_size=30,
                eval_batch_size=32,
                epochs=epochs,
            )
        if dataset == "oli2011":
            return cls(
                dataset="oli2011",
                feature_blocks=("skill_correct", "time_correct", "time_level", "attempt_level"),
                max_seq_len=1500,
                max_users=max_users,
                time_threshold=150,
                time_boundaries=(-1.2, -0.7, 0.75),
                batch_size=10,
                eval_batch_size=16,
                epochs=epochs,
            )
        if dataset == "assist17":
            # ASSIST17 chuỗi khá dài (~500 bước/HS), giới hạn max_seq_len=1000 & batch_size=16 cho nhẹ VRAM
            return cls(
                dataset="assist17",
                feature_blocks=DEFAULT_FEATURE_BLOCKS,
                max_seq_len=1000,
                max_users=max_users,
                time_threshold=400,
                time_boundaries=(-0.8, -0.6, 0.0),
                batch_size=16,
                eval_batch_size=16,
                epochs=epochs,
            )

        # Cấu hình chung an toàn cho các dataset mới mà thành viên tự đăng ký thêm
        return cls(
            dataset=dataset,
            feature_blocks=DEFAULT_FEATURE_BLOCKS,
            max_seq_len=500,
            max_users=5000 if max_users is None else max_users,
            time_threshold=400,
            time_boundaries=(-0.8, -0.6, 0.0),
            batch_size=24,
            eval_batch_size=32,
            epochs=epochs,
        )

    def with_feature_blocks(self, feature_blocks: Sequence[str]) -> "Config":
        """Tạo bản sao Config cập nhật danh sách feature_blocks thực tế có trong dataset."""
        return Config(
            dataset=self.dataset,
            feature_blocks=tuple(feature_blocks),
            extra_blocks=dict(self.extra_blocks),
            min_user_records=self.min_user_records,
            max_seq_len=self.max_seq_len,
            max_users=self.max_users,
            sample_seed=self.sample_seed,
            time_threshold=self.time_threshold,
            time_boundaries=self.time_boundaries,
            val_ratio=self.val_ratio,
            hidden_size=self.hidden_size,
            dropout=self.dropout,
            init_scale=self.init_scale,
            batch_size=self.batch_size,
            eval_batch_size=self.eval_batch_size,
            epochs=self.epochs,
            lr=self.lr,
            max_grad_norm=self.max_grad_norm,
            lambda_r=self.lambda_r,
            lambda_w1=self.lambda_w1,
            lambda_w2=self.lambda_w2,
            p_perturb=self.p_perturb,
            tau=self.tau,
            warmup_epochs=self.warmup_epochs,
            lambda_m3=self.lambda_m3,
        )

    def with_extra_blocks(self, extra_blocks: Dict[str, int]) -> "Config":
        """Trả về bản sao Config có gắn thêm các khối bẫy (vd: n_rand, n_spur)."""
        new_extra = dict(self.extra_blocks)
        new_extra.update(extra_blocks)
        new_blocks = tuple(self.feature_blocks) + tuple(
            k for k in extra_blocks.keys() if k not in self.feature_blocks
        )
        out = self.with_feature_blocks(new_blocks)
        out.extra_blocks = new_extra
        return out
