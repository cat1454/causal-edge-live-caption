# Huấn luyện các model của Live v2

Tài liệu này nối từng file trọng số trong [Release live-v2.0.0](https://github.com/cat1454/causal-edge-live-caption/releases/tag/live-v2.0.0) với script đã tạo ra nó. Chạy mọi lệnh từ thư mục gốc của repo, theo dạng `python -m scripts.<tên>`.

## Bảng model – script

| Trọng số | Huấn luyện | Đánh giá | Báo cáo kèm repo |
|---|---|---|---|
| `r1_v3_scene4d_dev_winner.pt` (R1 v3, hành động) | `train_pt_r1_scene4d_dev.py` | `eval_pt_r1_scene4d_test_once.py` | `output/pt_scene_memory_full/` |
| `r2_late_gated_det.pt` (R2, tương tác) | `train_pt_n2_r2_r3.py` | `eval_pt_n2_test.py` | `output/pt_n2/` |
| `r3_causal_temporal_det.pt` (R3, thuộc tính mang vác) | `train_pt_n2_r2_r3.py` | `eval_pt_n2_test.py` | `output/pt_n2/` |
| `r4_v2_causal_trained.pt` (R4 v2, dòng thời gian) | `train_and_test_pt_r4_v2.py` | cùng script, pha B | `output/pt_r4_v2/` |
| `A_gru_s42_lr0.5_f1_T2.pt` (C1, mô tả từng người) | `kaggle_pt_c1_refined_runner.py`, gọi `train_pt_c1_person_arch.py` | cùng runner, tổng hợp bằng `compare_pt_c1_refined.py` | `output/pt_c1_refined/` |
| `c2_event_captioner.pt` (C2, câu theo sự kiện) | `train_pt_c2_captioner.py` | cùng script | `output/pt_stage3/` |

Bản so sánh kiến trúc C1 (GRU, Transformer, DistilGPT-2) dùng `train_pt_c1_person_arch.py`, `kaggle_pt_c1_arch_runner.py`, `compare_pt_c1_arch.py`; kết quả ở `output/pt_c1_arch/`.
Bản UCA 310 video dùng `run_pt_uca_1b_local.py`, `run_pt_uca_1c_val_ablations.py`, `eval_pt_uca_1c_final_test_once.py`; kết quả ở `output/pt_uca/`.

## Thứ tự chạy

1. **Đặc trưng MEVA** (cần GPU): `package_kaggle_pt_meva_sahi_pose.py` đóng gói, `kaggle_pt_meva_sahi_pose_runner.py` chạy `extract_pt_meva_sahi_pose_full.py` trên Kaggle.
2. **R1 v3:** `train_pt_r1_scene4d_dev.py`.
3. **R2 và R3:** `train_pt_n2_r2_r3.py --features-dir <thư mục đặc trưng>`.
4. **R4 v2:** `train_and_test_pt_r4_v2.py`, dùng đầu ra của R1 v3, R2 và R3. Phần so sánh với R4 v1 cần thêm `output/pt_n3/r4_causal_trained.pt` từ `train_pt_n3_r4.py`.
5. **C1:** `train_pt_c1_person_v5.py` tạo cache `output/pt_n4_v5/models/n4_v5_packed_cache.npz`; `build_pt_c1_v9_cctvneg_data.py` tạo dữ liệu bổ sung; `package_kaggle_pt_c1_refined.py` đóng gói cho Kaggle 2× T4.
6. **C2:** `train_pt_c2_captioner.py --features-dir <thư mục đặc trưng>`.

## Những gì không có trong repo

- **Dữ liệu:** video và đặc trưng của MEVA, UCF-Crime/UCA, AVA, Charades, WiMANS, MSR-VTT và video quán cà phê. Tải từ nguồn gốc theo giấy phép của từng bộ.
- **Đường dẫn:** một số script dùng mặc định `D:/datasets/...`. Đổi bằng tham số dòng lệnh, hoặc sửa hằng số ở đầu file nếu script không có tham số đó.
- **Tài khoản Kaggle:** các script `package_kaggle_*` ghi sẵn tên tài khoản của nhóm. Đổi thành tài khoản của bạn trước khi chạy.

Vì thiếu dữ liệu, chỉ có repo này thì chưa huấn luyện lại được ngay; phần chạy trực tiếp chỉ cần tải trọng số.

## Lưu ý về tập kiểm tra

Các script `*_test_once.py` và pha B của R4 v2 dành cho **một lần** chấm trên tập test đã khóa. File `TEST_RUN_DONE.txt` đánh dấu lần chấm đã xong. Không xóa file này để chạy lại rồi chọn kết quả tốt hơn.

## Chạy test

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
```

Test chạy được trên CPU. `tests/test_pt_pycocoevalcap_java.py` cần có Java trong `PATH`.
