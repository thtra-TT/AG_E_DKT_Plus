# AG-EDKT+ (E-DKT + DKT+ + XAI-M7) — Bộ mã nguồn chuẩn hóa cho thực nghiệm đa dữ liệu

Mã nguồn PyTorch tự chứa 100%, dùng **đường dẫn tương đối hoàn toàn** (chạy giống nhau trên Windows / macOS / Linux, không dính đường dẫn ổ đĩa cố định). Chỉ cần bỏ file CSV vào `datasets/raw/<ten_bo>/` và chạy **1 lệnh duy nhất** là hệ thống tự động:

1. Xuất **4 biểu đồ EDA** phân bố tất cả các cột trong bộ dữ liệu.
2. Huấn luyện **tuần tự 3 mô hình** (`E-DKT gốc` → `E-DKT + DKT+` → `AG-EDKT+`) và tự xả VRAM GPU sau mỗi mô hình (nhẹ máy, đỉnh VRAM chỉ bằng 1 mô hình).
3. Đo đầy đủ các chỉ số chuẩn Knowledge Tracing: **`AUC(N)`**, **`R²`**, **`RMSE`**, **`mono_viol`** (lỗi ngược đơn điệu), **`SHAP_H`** (Exact Block-SHAP entropy chuẩn hóa), `w1` và kiểm định ghép cặp theo fold (**paired t-test + Holm-Bonferroni + Cohen's dz**).
4. Xuất **4 biểu đồ kết quả & XAI** + **file Excel riêng (5 sheet, có sẵn sheet `Copy_To_Master` khớp 100% bảng tổng 13 bộ)** + **CSV** + **JSON** vào thư mục `results/<ten_bo>/` *(toàn bộ chữ trên biểu đồ, bảng kết quả và báo cáo Excel đều xuất sẵn bằng **tiếng Anh học thuật** để chèn thẳng vào bài báo)*.

---

## 1. Cấu trúc thư mục dự án

```text
AG_E_DKT_Plus/
├── datasets/                          # Đặt dữ liệu ngay trong dự án (được .gitignore tránh push file nặng)
│   ├── raw/                           # Mỗi dataset nằm trong 1 thư mục con riêng
│   │   ├── assist09/
│   │   │   └── skill_builder_data_corrected.csv
│   │   ├── oli2011/
│   │   │   └── AllData_transaction_2011F.csv
│   │   ├── assist17/
│   │   │   └── anonymized_full_release_competition_dataset.csv
│   │   └── <ten_bo_moi>/
│   │       └── <file_du_lieu>.csv
│   ├── processed/                     # (Tùy chọn) Lưu file đã tiền xử lý trung gian
│   └── cache/                         # (Tùy chọn) Lưu cache tạm
├── data/
│   ├── loaders.py                     # Hàm đọc sạch dữ liệu (assist09, oli2011, assist17 + hàm dùng chung)
│   ├── registry.py                    # Đăng ký trung tâm các dataset (AVAILABLE_DATASETS)
│   ├── custom_template.py             # File mẫu cho thành viên tự thêm dataset mới trong 5 phút
│   ├── preprocessing.py               # Chuẩn hóa thời gian theo fold (0% rò rỉ) & tạo khối chéo E-DKT
│   └── torch_dataset.py               # DataLoader và padding theo batch
├── models/
│   ├── edkt.py                        # Kiến trúc E-DKT gốc (1 lớp LSTM hidden=200, không Autoencoder)
│   ├── losses.py                      # Hàm phạt DKT+ (0.1, 0.003, 3.0) & mốc trần Oracle M3
│   └── m7.py                          # Thành phần XAI nội sinh M7 (hoán đổi đồng bộ theo độ nhạy từng biến)
├── training/trainer.py                # Vòng lặp huấn luyện thống nhất 6 cấu hình mô hình
├── evaluation/
│   ├── metrics.py                     # AUC(N), R², RMSE, mono_viol, waviness (w1)
│   ├── block_shap.py                  # Exact Block-SHAP (2^K tổ hợp) & SHAP_H
│   └── stats.py                       # Paired t-test theo fold + Holm-Bonferroni + Cohen's dz
├── visualization/plots.py             # Xuất 8 biểu đồ PNG 300 DPI màu học thuật (có cờ --bw)
├── reporting/excel_exporter.py        # Xuất file Excel riêng 5 sheet & CSV vào results/<dataset>/
├── scenarios/                         # Các kịch bản tạo bẫy (step/persist/multi) & OOD tự nhiên
├── tests/self_test.py                 # Kiểm tra nhanh toàn bộ hệ thống (--self-test)
├── results/                           # Tự động tạo: results/<dataset>/figures/ + .xlsx + .csv + .json
├── config.py                          # Siêu tham số cố định toàn nhóm & tự tìm CSV tương đối
├── run_experiment.py                  # Điểm chạy CLI chính
└── requirements.txt
```

---

## 2. Cài đặt môi trường

### Windows (PowerShell)
```powershell
cd AG_E_DKT_Plus
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / macOS
```bash
cd AG_E_DKT_Plus
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Lưu ý GPU:** Nếu máy có card NVIDIA, cài PyTorch hỗ trợ CUDA từ https://pytorch.org/get-started/locally/ để chạy nhanh gấp 5–10 lần CPU.

---

## 3. Đặt dữ liệu & Chạy thực nghiệm (chỉ 1 lệnh)

Đặt file CSV gốc vào `datasets/raw/<ten_bo>/` (ví dụ `datasets/raw/assist17/anonymized_full_release_competition_dataset.csv`).  
*(Mẹo: nếu trong `datasets/raw/<ten_bo>/` chỉ có đúng 1 file `.csv`/`.txt`/`.tsv`, code sẽ tự nhận luôn kể cả khi bạn đặt tên file khác!)*

### Các lệnh thường dùng nhất

```powershell
# 0. Kiểm tra nhanh toàn bộ mã nguồn (chạy trước lần đầu)
python run_experiment.py --self-test

# 1. CHẠY CHUẨN FULL (5 folds × 3 mô hình: edkt, dkt_plus, ag_edkt_plus + 8 biểu đồ + Excel riêng)
python run_experiment.py --dataset assist17

# 2. Chỉ xuất 4 biểu đồ EDA để kiểm tra các cột dữ liệu trước khi train (chạy mất vài giây)
python run_experiment.py --dataset assist17 --eda-only

# 3. Chạy thử nhanh kiểm tra pipeline trên dataset mới (1 fold, 5 epoch để kịp bật XAI-M7, vẫn xuất đủ 8 ảnh & Excel)
python run_experiment.py --dataset assist17 --quick

# 4. Chỉ chạy 1 hoặc 2 mô hình nếu máy yếu hoặc muốn chạy tách lẻ
python run_experiment.py --dataset assist17 --models edkt ag_edkt_plus

# 5. Chạy nhiều seed cho báo cáo chính thức (vd 3 seed = 15 lượt/mô hình)
python run_experiment.py --dataset assist09 --folds 5 --seeds 42 43 44

# 6. Chỉ định đường dẫn file CSV tương đối khác hoặc xuất ảnh đen-trắng để in báo cáo
python run_experiment.py --dataset assist17 --csv datasets/raw/assist17/my_file.csv --bw
```

### Các lệnh kịch bản bẫy & dịch chuyển phân bố (OOD) *(tùy chọn khi cần đánh giá độ bền)*

```powershell
# Bẫy bước rho=0.80 và rho=0.95
python run_experiment.py --dataset assist09 --scenario step_trap --rho 0.80 --folds 5 --seeds 42 43 44 --models edkt dkt_plus m7_random_dktp ag_edkt_plus oracle_m3
python run_experiment.py --dataset assist09 --scenario step_trap --rho 0.95 --folds 5 --seeds 42 --models edkt dkt_plus ag_edkt_plus oracle_m3

# Bẫy trơn cố định theo học sinh & Đa bẫy
python run_experiment.py --dataset assist09 --scenario persist_trap --folds 5 --seeds 42 --models edkt dkt_plus ag_edkt_plus oracle_m3
python run_experiment.py --dataset assist09 --scenario multi_trap --folds 5 --seeds 42 --models edkt dkt_plus ag_edkt_plus oracle_m3

# Dịch chuyển tự nhiên theo trường học / hành vi (ASSIST09)
python run_experiment.py --dataset assist09 --scenario ood_school --folds 5 --seeds 42
python run_experiment.py --dataset assist09 --scenario ood_behavior --folds 1 --seeds 42 43 44
python run_experiment.py --dataset assist09 --scenario ood_school_tier --folds 1 --seeds 42 43 44 --models edkt dkt_plus ag_edkt_plus oracle_m3
```

---

## 4. Quy ước chung toàn nhóm khi thêm bộ dữ liệu mới

Để bảng so sánh trên cả 13 bộ dữ liệu hoàn toàn công bằng (không bị đánh giá là "mỗi người chọn siêu tham số một kiểu"), nhóm thống nhất nguyên tắc **80% Khung cố định — 20% Loader linh hoạt**:

| Nhóm việc | Chi tiết | Ai quyết định? |
|---|---|---|
| **Cố định 100% toàn nhóm** | Chia 5-fold CV theo `user_id` (`seed=42`, `val=15%`), giữ HS `≥ 3` tương tác, lấy mẫu chuẩn `5,000` HS (`seed=42`) cho bộ lớn, chuẩn hóa thời gian riêng trong từng train fold (`0%` rò rỉ), giữ nguyên siêu tham số `E-DKT` (`hidden=200`, không AE), `DKT+` (`0.1 / 0.003 / 3.0`), `XAI-M7` (`p=0.5, warmup=3`), công thức `AUC(N)/R²/RMSE/mono_viol/SHAP_H` & kiểm định `p_holm`. | **Khung code tự lo — KHÔNG sửa** |
| **Linh hoạt theo đặc thù bộ dữ liệu** | Đọc file nguồn (`.csv`/`.txt`/join metadata), lọc dòng lỗi (`correct` ngoài `{0,1}`, thiếu `skill_id`), sắp xếp đúng thứ tự thời gian, chọn 1–3 cột hành vi giàu có thật trong bộ đó (vd `first_action`, `attempt_level`, `confidence`, `part`, `difficulty`) và rời rạc hóa về mã nguyên `0..K-1`. | **Thành viên phụ trách bộ đó tự viết trong 1 hàm `load_<ten_bo>()`** |

### 3 bước thêm bộ dữ liệu mới (mất ~5 phút)

1. **Đặt file dữ liệu:** Tạo thư mục `datasets/raw/<ten_bo>/` và chép file CSV/TXT vào đó.
2. **Viết hàm `load_<ten_bo>()`:** Mở file mẫu [`data/custom_template.py`](data/custom_template.py), sao chép khung hàm sang [`data/loaders.py`](data/loaders.py) rồi điền tên các cột thực tế của dataset (có sẵn 2 hàm tiện ích `subsample_users` và `remap_id_column` để dùng luôn).
3. **Đăng ký 2 chỗ nhỏ:**
   - Thêm `<ten_bo>` vào `AVAILABLE_DATASETS` và 1 nhánh `elif dataset == "<ten_bo>":` trong [`data/registry.py`](data/registry.py).
   - *(Tùy chọn)* Thêm cấu hình `max_seq_len` / `batch_size` / `feature_blocks` riêng trong `Config.for_dataset()` của [`config.py`](config.py) (nếu không thêm, hệ thống tự dùng cấu hình an toàn `max_users=5000, max_seq_len=500`).
4. **Kiểm tra & chạy:**
   ```powershell
   python run_experiment.py --dataset <ten_bo> --eda-only   # Soi 4 ảnh EDA xem cột nào bị lệch/rỗng không
   python run_experiment.py --dataset <ten_bo> --quick      # Chạy thử 1 fold 5 epoch xem có lỗi RAM/VRAM không
   python run_experiment.py --dataset <ten_bo>              # Chạy full 5 folds × 3 mô hình!
   ```

---

## 5. Kết quả đầu ra ở đâu & Cách điền vào Excel tổng

Mỗi bộ dữ liệu xuất toàn bộ kết quả vào thư mục riêng **`results/<dataset>/`** (code không tự chỉnh sửa file Excel tổng để tránh xung đột khi nhiều thành viên chạy cùng lúc):

```text
results/<dataset>/
├── figures/                                   # 8 ảnh PNG 300 DPI màu học thuật (đưa thẳng vào báo cáo/slide)
│   ├── eda_01_overview_correct_seqlen.png     # Tỷ lệ Đúng/Sai & Phân bố độ dài chuỗi học sinh
│   ├── eda_02_time_and_skills.png             # Phân bố thời gian phản hồi & Top 15 kỹ năng nhiều nhất
│   ├── eda_03_behavioral_columns.png          # Phân bố tất cả cột hành vi giàu + đường tỷ lệ làm đúng
│   ├── eda_04_filter_summary.png              # Phễu làm sạch dữ liệu & bảng thống kê cột
│   ├── res_01_metrics_comparison.png          # So sánh 3 mô hình trên 5 chỉ số chuẩn KT (± std)
│   ├── res_02_learning_curves.png             # Đường cong Train BCE & Val AUC theo epoch (có mốc epoch 4)
│   ├── res_03_block_shap_attribution.png      # Tỷ trọng đóng góp Exact Block-SHAP trên từng khối đặc trưng
│   └── res_04_summary_table.png               # Ảnh bảng tổng hợp kết quả sắc nét
├── <dataset>_<scenario>_report.xlsx           # File Excel riêng gồm 5 sheet chuẩn hóa
├── <dataset>_<scenario>_summary.csv           # Bảng tổng hợp dạng CSV (UTF-8 BOM, mở đẹp trên Excel Windows)
└── <dataset>_<scenario>.json                  # Toàn bộ log từng fold, epoch & kiểm định thống kê
```

### Cách dán vào bảng Excel tổng 13 bộ trong 5 giây
1. Mở `results/<dataset>/<dataset>_clean_report.xlsx` → vào sheet đầu tiên **`Copy_To_Master`**.
2. Bôi đen đúng 30 ô số của hàng 6 (từ cột **`E6`** đến **`AH6`** — đã xếp đúng 100% thứ tự `AG-EDKT+` | `E-DKT` | `E-DKT + DKT+` × 5 cặp `AUC(N), R², RMSE, mono_viol, SHAP_H`).
3. Bấm **Ctrl+C** rồi dán thẳng vào hàng tương ứng của bộ dữ liệu đó trong file Excel tổng. Các thông số `#HS/#Kỹ năng`, `#Khối (dim)`, thời gian chạy và kiểm định `p_holm` nằm ngay ở các sheet kế bên (`Dataset_Info_Row`, `Statistical_Test`).
