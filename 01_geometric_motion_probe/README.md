# 01 — Geometric Motion Probe

**Câu hỏi nghiên cứu**: Khi robot học hành động, các representation nội tại của model có thực sự "hiểu" chuyển động hình học (translation magnitude, direction) không — hay chỉ là pattern surface-level?

**Phương pháp**: Linear probe — lấy feature vector → train Ridge regression / MLP → dự đoán translation magnitude (mm) → đo R². R² cao = feature chứa thông tin hình học thực sự.

**Ngày chạy**: 2026-06-24 → 2026-06-27  
**Kết quả raw**: `/data/minhdo/outputs/lapa-geo-correlation/`

---

## Các feature được probe

### Track A — RGB features (LAPA-7B)

Trích xuất on-the-fly từ video RGB, không dùng depth.

| Feature | Dim | Mô tả |
|---------|-----|-------|
| `pre_vq` | 64 | VQGAN encoder output **trước** codebook lookup — continuous, giữ nhiều chi tiết nhất |
| `post_vq` | 64 | VQGAN encoder output **sau** codebook — đã quantize, mất một phần thông tin |
| `pre_mlp` | 4096 | LLaMA-2 hidden state trước lớp cuối — high-level, language-like |
| `mlp_last` | 4096 | LLaMA-2 hidden state sau layer norm cuối — representation output cuối cùng |

### Track A — Depth features (LAQ)

Trích xuất từ depth map được generate bằng Depth-Anything-V2.

| Feature | Dim | Mô tả |
|---------|-----|-------|
| `depth pre_vq` | 1024 | VQGAN encoder trên depth map — continuous |
| `depth post_vq` | 32 | Depth codes sau quantize: 4 tokens × 8-vocab → one-hot 32d |

### Track B — Libero-10 features (pre-extracted)

Output từ nhiều model được train để predict depth feature từ RGB.

| Feature | Dim | Mô tả |
|---------|-----|-------|
| `z_depth_feature_gt` | 1024 | Ground truth depth feature (LAQ encode depth map thật) |
| `z_depth_indices_gt` | 4×int | Ground truth depth codes — quantized |
| `z_depth_feature_pred_model2` | 1024 | Model 2 predict depth feature từ RGB (kiến trúc nhỏ hơn) |
| `z_depth_feature_pred_model3` | 1024 | Model 3 — tương tự |
| `z_depth_feature_pred_model4` | 1024 | Model 4 predict depth feature từ RGB (kiến trúc lớn hơn) |
| `z_rgb_feature_input` | 4096 | RGB feature dùng làm input cho các prediction model |

---

## Kết quả

### Track A — LIBERO-100 test (10,121 frames)

| Cell | Feature | Target | R² (Ridge) | R² (MLP) | MAE (Ridge) | Baseline MAE |
|------|---------|--------|-----------|---------|------------|-------------|
| A | RGB pre_vq | translation_mag_mm | 0.060 | 0.085 | 2.975 | 3.088 |
| A | RGB pre_vq | translation_direction | 0.035 | 0.091 | — | — |
| B | RGB post_vq | translation_mag_mm | 0.029 | 0.067 | 3.033 | 3.088 |
| B | RGB post_vq | translation_direction | 0.028 | 0.060 | — | — |
| **C** | **Depth pre_vq** | **translation_mag_mm** | **0.807** | **0.796** | **1.224** | **3.088** |
| C | Depth pre_vq | translation_direction | 0.764 | 0.709 | — | — |
| D | Depth post_vq | translation_mag_mm | 0.532 | 0.572 | 2.000 | 3.088 |
| D | Depth post_vq | translation_direction | 0.494 | 0.521 | — | — |

### Track A — CALVIN validation (210 frames)

| Cell | Feature | Target | R² (Ridge) | R² (MLP) |
|------|---------|--------|-----------|---------|
| A | RGB pre_vq | translation_mag_mm | −0.026 | −0.221 |
| B | RGB post_vq | translation_mag_mm | 0.056 | −0.396 |
| **C** | **Depth pre_vq** | **translation_mag_mm** | **0.424** | **0.283** |
| C | Depth pre_vq | translation_direction | **0.693** | 0.265 |
| D | Depth post_vq | translation_mag_mm | 0.480 | 0.287 |
| D | Depth post_vq | translation_direction | 0.400 | 0.338 |

### Track B — LIBERO-10 val (138,090 frames, 500 videos)

Grouped split by video_id (không leakage), Ridge only.

| Feature | Dim | R² train | R² test | MAE test | Ridge α |
|---------|-----|---------|---------|---------|---------|
| Baseline (mean) | — | 0.000 | −0.001 | 0.219 | — |
| GT depth feature | 1024 | 0.152 | **0.137** | 0.195 | 1e-5 |
| GT depth indices (one-hot) | 32 | 0.152 | **0.137** | 0.195 | 1e-5 |
| Model 2 predicted depth feat | 1024 | 0.546 | **0.478** | 0.148 | 1e-4 |
| **Model 4 predicted depth feat** | **1024** | **0.578** | **0.496** | **0.144** | **1e-5** |

---

## Nhận xét & Insights

### 1. Depth >> RGB cho geometric motion
RGB features (cả pre_vq và post_vq) có R² < 0.09 trên LIBERO, xấp xỉ 0 trên CALVIN.  
Depth pre_vq đạt R² = **0.807** (LIBERO) — hơn RGB 9× về R².

### 2. Continuous tốt hơn quantized (Track A)
- Depth pre_vq (R²=0.807) > Depth post_vq (R²=0.532) trên LIBERO test.
- Quantization làm mất ~34% variance explained cho translation magnitude.

### 3. Predicted depth > GT depth (Track B) — điều bất ngờ
- GT depth feature: R² = 0.137
- Model 4 predicted depth: R² = 0.496 — gấp 3.6× GT depth feature

**Giải thích**: Model học predict depth từ RGB buộc phải học những cue động học (optical flow, object motion) thay vì raw depth texture. Feature đó cô đọng thông tin về chuyển động hơn là depth tuyệt đối.

### 4. LIBERO vs CALVIN gap
Depth pre_vq: R²=0.807 (LIBERO) vs R²=0.424 (CALVIN).  
CALVIN có ít frames hơn nhiều (210 vs 10,121) và domain khác — gap này phần nào do data size, phần nào do domain shift.

---

## Cấu trúc file kết quả

```
/data/minhdo/outputs/lapa-geo-correlation/
├── track_a_20260625/
│   ├── A_rgb_prevq__libero100_test/summary.csv
│   ├── A_rgb_prevq__calvin_validation/summary.csv
│   ├── B_rgb_postvq__libero100_test/summary.csv
│   ├── B_rgb_postvq__calvin_validation/summary.csv
│   ├── C_depth_prevq__libero100_test/summary.csv
│   ├── C_depth_prevq__calvin_validation/summary.csv
│   ├── D_depth_postvq__libero100_test/summary.csv
│   └── D_depth_postvq__calvin_validation/summary.csv
└── outputs/
    └── libero3_grouped_probe_20260627_001826/
        ├── summary.csv
        ├── results.json
        └── predictions.npz
```
