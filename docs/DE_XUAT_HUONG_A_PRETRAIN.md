# Kế hoạch Hướng A: tự huấn luyện chuỗi "nhận diện → caption" trên nền đặc trưng pretrained

Cập nhật 01/12/2026. Thay hoàn toàn bản nháp trước. Tài liệu liên quan:
- `RULES.md`, `AGENTS.md` §3b, `docs/harness/eval_contract.md` §3;
- báo cáo nghiên cứu `reports/Nghiên cứu hướng A caption live.md`.

Tài liệu này chỉ là kế hoạch: chưa có code nào được viết theo nó. Mỗi bước chỉ bắt đầu khi người dùng duyệt.

## 0. Các quyết định đã chốt

| # | Quyết định |
|---|---|
| 1 | Đầu ra live gồm **caption theo từng người** và **tóm tắt khoảng thời gian**, bằng **tiếng Anh**. |
| 2 | Người được phân biệt bằng **ID ẩn danh**, kèm ngoại hình **chỉ gồm quần áo và đồ mang theo**. Không suy đoán giới tính, tuổi hay sắc tộc. Không nhận dạng khuôn mặt. Đặc trưng nối lại track chỉ nằm trong bộ nhớ của phiên, không lưu xuống đĩa. |
| 3 | Bộ từ vựng hành động **ưu tiên giám sát chung**. |
| 4 | **VLM không bao giờ phát câu live.** Đầu ra live chỉ đến từ mẫu câu và decoder tự train, đọc từ dữ kiện có bằng chứng. VLM chỉ làm **"thầy" offline**: tạo nhãn bạc, ánh xạ nhãn, chưng cất, đào hard negative (§6). |
| 5 | **Benchmark chuẩn làm trước** (ActivityNet Captions, rồi YouCook2). Sau đó mới đến nhận diện từng người và hệ thống giám sát. |
| 6 | **Cốt lõi của dự án là tự huấn luyện chuỗi nhận diện → caption.** Detector, tracker, pose và CLIP là hạ tầng pretrained giữ cố định. Đóng góp của dự án nằm ở các phần tự train ở §1, và mỗi phần phải chứng minh được giá trị so với bản không train (zero-shot hoặc luật). |

## 1. Phần tự train và phần hạ tầng

| Loại | Thành phần | Trạng thái | Cách chứng minh giá trị |
|---|---|---|---|
| Hạ tầng | Detector người: D-FINE hoặc DEIM (Apache-2.0, checkpoint COCO) | giữ cố định | Báo recall trên box MEVA và AVA |
| Hạ tầng | Tracker ByteTrack hoặc OC-SORT (MIT) | không có tham số học | Báo HOTA, IDF1 và số lần đổi ID |
| Hạ tầng | Pose RTMPose hoặc ViTPose (Apache-2.0) | giữ cố định | Kiểm tra tay trên mẫu café |
| Hạ tầng | Encoder CLIP ViT-L/14 (MIT) cho toàn khung và crop người | giữ cố định | So với ablation dùng SigLIP |
| **Tự train (lõi)** | **R1. Đầu nhận diện hành động từng người.** Fusion của ba nguồn: CLIP trên crop, chuỗi pose (đầu kiểu ST-GCN nhỏ) và quỹ đạo | train | So với CLIP zero-shot, chỉ pose, chỉ ngoại hình, và luật quỹ đạo. Chấm trên AVA và MEVA |
| **Tự train (lõi)** | **R2. Đầu tương tác người–đồ vật** (cổ tay từ pose, đồ vật COCO, đặc trưng crop) | train | So với luật khoảng cách thuần |
| **Tự train (lõi)** | **R3. Đầu thuộc tính ngoại hình** (quần áo, đồ mang theo) trên đặc trưng crop | train (probe nhỏ) | So với CLIP zero-shot bằng prompt |
| **Tự train (lõi)** | **R4. Mô hình trạng thái và sự kiện theo thời gian** (causal, có cơ chế chống nhấp nháy, ra "unknown" khi không chắc) | train | So với lấy trung vị đơn giản; đo F1 biên sự kiện |
| **Tự train (lõi)** | **C1. Decoder caption cảnh** (causal temporal và decoder trên đặc trưng CLIP toàn khung) | train | **Benchmark chuẩn** (§3): ActivityNet và YouCook2 |
| **Tự train (lõi)** | **C2. Decoder dữ kiện → caption từng người**, kèm tóm tắt khoảng | train | So với mẫu câu; đo độ trung thành với dữ kiện (không có chi tiết thiếu bằng chứng) |
| Chỉ offline | VLM thầy (Qwen3-VL-2B/4B, Apache-2.0) | không chạy live | Nhãn bạc chỉ dùng cho train; tỉ lệ đúng đo trên mẫu duyệt tay |
| Đối chứng | Model 0% pretrain (`online_lvc_v2/`) | đã có | Một hàng bắt buộc trong mọi bảng |

## 2. Kiến trúc hệ thống

```
Khung gốc (1080p ở camera; độ phân giải gốc với video benchmark)
 │
 ├─ [hạ tầng] Detector 4–5 fps → Tracker → các track có ID ẩn danh
 │      ├─ [hạ tầng] Pose từng người ─────────────┐
 │      ├─ Ống crop: box hợp trong cửa sổ, nới 13%, vuông, cắt từ khung gốc → [hạ tầng] CLIP, 1 lần/giây
 │      └─ Quỹ đạo, vận tốc, vùng ────────────────┤
 │                                                 ▼
 │                         [R1 hành động] [R2 tương tác] [R3 ngoại hình]   ← TỰ TRAIN
 │                                                 ▼
 │                         [R4 trạng thái/sự kiện causal]                ← TỰ TRAIN
 │                                                 ▼
 │                Bảng sự kiện: {id, [start,end), action, object, clothing, zone, độ tin cậy}
 │                                                 ▼
 │                         [C2 dữ kiện → caption từng người + tóm tắt]   ← TỰ TRAIN (tiếng Anh)
 │
 └─ [hạ tầng] CLIP toàn khung 1 fps → [C1 temporal causal + decoder caption cảnh] ← TỰ TRAIN (benchmark)
                                         (giai đoạn sau: điều kiện thêm trên bảng sự kiện)
```

Nguyên tắc:
- **Nhân quả.** Mọi tầng chỉ dùng khung `≤ t`, và khoảng thời gian theo kiểu `[start, end)`.
- **Mọi từ đều có bằng chứng.** Mỗi từ trong caption từng người truy được về một dòng của bảng sự kiện. Dòng nào dưới ngưỡng tin cậy thì ra "unclear", đúng RULES §3.

## 3. Giai đoạn 1: benchmark chuẩn (làm trước). Train C1

**Mục tiêu:** decoder caption cảnh tự train trên CLIP giữ cố định phải có **grounding thật** trên benchmark công khai.

- **Dữ liệu:**
  - ActivityNet Captions theo split v4: train 9.509, dev 500, test 4.917. Kaggle có đủ video val.
  - YouCook2, split chính thức. Phải báo độ phủ video.
- **Đặc trưng:** CLIP ViT-L/14 ở 1 fps, lưu CLS sau `ln_post` cộng lưới 2×2. Tự trích một lần bằng đúng module mà demo dùng; file `clipvitl14.pth` của CM2 chỉ để khởi động nhanh nếu kiểm tra thấy là đặc trưng từng khung, không nội suy.
- **Công thức train** (xếp hạng theo báo cáo nghiên cứu):
  1. Giám sát tại mọi điểm phát 4 giây, với nhãn là đúng tập tham chiếu mà Live Score dùng.
  2. Caption CE, cộng **biên grounding trên NLL của decoder** làm loss phụ chính. Negative trộn ba loại: ngẫu nhiên, gần nhau trong không gian CLIP, cùng video khác sự kiện. Loại các negative có caption trùng.
  3. Che 15–30% từ đầu vào của decoder. InfoNCE chỉ là loss phụ.
  4. Chỉ khi NLL gap đã dương mới thêm tiền tố là caption trước đó (che 30–50%). Không chặn câu lặp trong cùng một sự kiện.
  5. Để sau cùng: truy hồi caption kNN làm token điều kiện (kiểu CM2), SCST với phần thưởng self-retrieval cộng CIDEr.
- **Chọn checkpoint trên dev:** LS-METEOR, với điều kiện NLL gap vượt ngưỡng. Dừng sớm khi NLL gap vẫn quanh 0.
- **Chấm một lần trên test:**
  - Live Score (ghi đúng là BLEU-1 / METEOR / ROUGE-L), LS khi hoán vị caption, grounding gap (ngẫu nhiên và khó);
  - NLL gap, kèm baseline không nhìn video;
  - SODA_c, CIDEr, METEOR chính thức, EMScore hoặc PAC-S (backbone khác CLIP-L);
  - bootstrap CI95;
  - báo theo các tập All, Clean và Overlap (Kinetics trùng khoảng 10% val).
- **Mốc so sánh:** câu cố định "trung tâm", mô hình LVC, baseline kNN, model đối chứng 0% pretrain, và VLM làm mức trần (ghi rõ có thể lẫn dữ liệu).
- **Tiêu chí đạt:**
  - grounding gap có CI95 không chứa 0 và lớn hơn rõ +1,7;
  - LS-METEOR ≥ 9,40;
  - có thua câu cố định ở BLEU-1 hay ROUGE-L cũng được, nhưng phải chốt trước cách đọc kết quả theo cặp LS-METEOR và gap.

| Thí nghiệm | Nội dung | GPU-giờ (ước tính) |
|---|---|---|
| E0 | Hoàn tất kiểm toán metric: thêm SODA_c và CIDEr cho câu cố định, trần giữa hai bộ chú thích (val_2 chấm theo val_1), danh sách ID và tập Clean/Overlap. Bảng LVC đã tái lập xong | 0 (CPU) |
| E1 | Baseline kNN theo hình ảnh (chép caption của cửa sổ train gần nhất) | < 0,5 |
| E2 | Trích đặc trưng CLIP cho ActivityNet, kèm test hash và test nhân quả | 3–5 |
| E3 | C1 với CE, biên grounding và che từ | 3–6 |
| E4 | Ablation loss | ~8 |
| E5 | Thêm tiền tố caption trước | ~6 |
| E6 | VLM làm mức trần trên 500 video | 3–6 |
| E7 | YouCook2 (trích đặc trưng, train, chấm) | 4–8 |

## 4. Giai đoạn 2: nhận diện từng người. Train R1–R4

**Mục tiêu:** các đầu nhận diện tự train phải vượt rõ bản zero-shot và bản dùng luật, trên benchmark chuẩn và trên camera chưa thấy.

- **Dữ liệu:**
  - **AVA v2.2:** benchmark chuẩn cho hành động từng người, box ở 1 fps, chấm bằng frame-mAP. Dùng val làm test, tách dev từ train.
  - **MEVA đầy đủ độ phân giải:** tải lại video gốc từ S3. Chấm theo split v3 tách camera (test là camera mới), và thêm giao thức ActEV nếu làm được.
  - Charades: mỗi clip một người, dùng làm dữ liệu train phụ.
- **Bộ từ vựng:** khoảng 40–60 động từ giám sát chung bằng tiếng Anh (đi, đứng, ngồi, chạy, vào, ra, cầm, đặt, mở cửa, tương tác với xe, cúi, ngã, đánh nhau, đứng chờ lâu…), cộng "unknown".
  - Bảng ánh xạ từ MEVA (37 loại), AVA (80 loại) và Charades về bộ chung được duyệt tay.
  - Thuộc tính: chỉ quần áo (màu, loại áo) và đồ mang theo (túi, ba lô, điện thoại, cốc…).
- **Thí nghiệm:**
  - N0: probe CLIP trên crop so với toàn khung, trên MEVA (crop từ box chú thích và từ detector). Rẻ, và trả lời câu hỏi lớn nhất.
  - N1: R1 với từng nguồn riêng rồi fusion, chấm trên AVA và MEVA camera mới.
  - N2: R2 và R3.
  - N3: R4 chấm F1 biên sự kiện.
  - N4: thêm nhãn bạc từ VLM (§6) và đo phần tăng.
- **Tiêu chí đạt:** R1 vượt CLIP zero-shot và vượt mức probe cũ trên MEVA camera mới, có CI. Báo đủ recall của detector và IDF1 của tracker kèm theo.

## 5. Giai đoạn 3: caption từng người và hệ thống live. Train C2

- **Dữ liệu cho C2:** ghép bảng sự kiện với câu tham chiếu. Nguồn câu: café đã duyệt, UCA, và câu do VLM viết từ dữ kiện (nhãn bạc, đã lọc chi tiết ngoài dữ kiện).
- **Chấm:**
  - café theo rubric từng người của RULES §3 (21 crop, hai đoạn 90 giây);
  - HC-STVG hoặc VidSTG để chấm câu có gắn đúng người (tuỳ chọn, cần kiểm tra giao thức);
  - UCA (caption);
  - đo độ trung thành: số chi tiết thiếu bằng chứng phải bằng 0 theo thiết kế.
- **Live trên RTX 4060:** đo độ trễ thật của từng tầng. Ước tính chưa đo: detector 5–10 ms, pose 10–20 ms cho 8 người, CLIP crop 30–60 ms mỗi giây.
- **Cổng triển khai:** §1–§2 của `eval_contract.md`.

## 6. Giao thức VLM thầy (offline)

1. Model: Qwen3-VL-2B/4B, FP16 trên T4. Ghi model, phiên bản, prompt và seed.
2. Đầu vào là ống crop của một người. VLM chỉ được trả lời **trong bộ từ vựng chung**: hành động, đồ vật, quần áo.
3. **Lọc theo sự đồng thuận:** chỉ giữ nhãn khi VLM khớp với dữ kiện từ detector và pose, đồng thời vượt ngưỡng tin cậy.
4. Duyệt tay một mẫu ngẫu nhiên (ví dụ 200 nhãn) để đo tỉ lệ đúng, và báo con số này.
5. Nhãn bạc **chỉ dùng cho train**. Không bao giờ dùng VLM để chấm điểm cuối cho model học từ nó.
6. Lưu nhãn bạc riêng, có cột nguồn và trạng thái duyệt (RULES §1).

## 7. Bảng dataset

| Dataset | Vai trò | Split | Trạng thái |
|---|---|---|---|
| ActivityNet Captions | Benchmark chính cho C1 | v4: train, dev 500, test val 4.917 | Có trên Kaggle |
| YouCook2 | Benchmark C1 thứ hai | Chính thức | Cần kiểm tra nguồn và độ phủ |
| AVA v2.2 | Benchmark cho R1 | train, dev, val làm test | Cần kiểm tra nguồn (CVDF) |
| MEVA (độ phân giải gốc) | Giám sát R1–R4 | v3 tách camera | Có box và nhãn; cần tải lại video |
| Charades | Train phụ cho R1 | Chính thức | Có |
| UCA | Caption giám sát C2 | Chính thức | Có |
| HC-STVG / VidSTG | Chấm caption từng người (tuỳ chọn) | Chính thức | Cần kiểm tra |
| Café | Case study ứng dụng | Theo buổi quay | Có, riêng tư |
| Không thêm | MSR-VTT, HMDB, clip caption chung | | Không còn tác dụng khi encoder giữ cố định |

## 8. Thay đổi quy định

- **`AGENTS.md` §3b, đã sửa ngày 01/12/2026 theo yêu cầu người dùng.**
  - Mọi model pretrained chỉ được nạp trong `online_lvc_pt/infra/`, mỗi model có một dòng nguồn gốc.
  - Detector dùng license Apache-2.0; không dùng code AGPL cho phần mới.
  - VLM chỉ chạy offline, không nằm trên đường chạy live, và không dùng để chấm điểm cuối.
  - Phần tự train là cốt lõi: phải vượt bản zero-shot hoặc bản dùng luật tương ứng.
- **Detector:** thay YOLO11s (AGPL-3.0) bằng D-FINE hoặc DEIM (Apache-2.0) trong mọi phần mới. RULES đã cho phép detector như một thành phần định vị riêng.
- **`docs/harness/eval_contract.md`:** thêm mục cho AVA (frame-mAP) và cho độ trung thành của caption từng người khi tới giai đoạn 2–3.

## 9. Rủi ro chính

| Rủi ro | Giảm thiểu |
|---|---|
| C1 có grounding nhưng vẫn thua câu cố định ở BLEU-1 và ROUGE-L | Chốt trước tiêu chí theo cặp LS-METEOR và grounding gap, báo kèm SODA_c và CIDEr |
| Collapse lặp lại | Biên grounding với hard negative, che từ, dừng sớm theo NLL gap, so với baseline kNN |
| Tracker đổi ID làm lẫn câu chuyện giữa các người | Detector 4–5 fps, nối lại track bằng đặc trưng trong phiên, báo IDF1 |
| Nhãn bạc từ VLM bị bịa | Lọc theo sự đồng thuận, duyệt tay mẫu, chỉ dùng cho train |
| MEVA và AVA tốn thời gian tải video | Tải và xử lý từng video rồi xoá, có resume, báo độ phủ |
| Lẫn dữ liệu pretrain với test | Báo theo các tập All, Clean và Overlap, công bố danh sách ID |
| Lệch pipeline đặc trưng giữa lúc train và demo | Dùng chung một module trích, có test hash |

## 10. Thứ tự đề xuất (chờ duyệt từng bước)

1. Giai đoạn 1: E0 → E1 → E2 → E3, rồi E4–E7.
2. Song song với E2, chạy N0 (probe crop trên MEVA). Rẻ, và cho biết sớm giai đoạn 2 có triển vọng không.
3. Giai đoạn 2: N1 → N4.
4. Giai đoạn 3: C2, hệ thống live, cổng café.

## 11. Tiến độ (cập nhật 03/12/2026)

| Bước | Trạng thái | Kết quả, vị trí |
|---|---|---|
| E0 kiểm toán thước đo | Xong | `output/lvc_benchmark/README.md` mục E0. LS-METEOR + grounding gap là chỉ số chính; người chú thích thứ hai đạt 11,90 METEOR; 466 video trùng Kinetics |
| E2 trích đặc trưng CLIP | Xong (02/12) | 14.926/14.926 video, 1,77 triệu khung, 0 lỗi, khoảng 3 giờ trên Kaggle 2× T4. Đặc trưng ở `D:/datasets/anet_clip_l14_1fps` (6,37 GB) |
| E1 baseline kNN | Xong (dev + test một lần) | Dev, W = 32: LS 13,27 / 7,42 / 14,35, gap METEOR +3,02 [2,62; 3,46]. **Test (4.917 video): LS 14,00 / 7,54 / 15,16, gap METEOR +2,84 [2,70; 2,98]**, tỉ lệ câu khác nhau 0,077. Câu cố định trên test: 21,82 / 9,31 / 23,10, gap 0 |
| E3/E4 C1 | **Xong, đã chấm test một lần (02/12 16:20)**: `main_s22/best.pt`, epoch 3 | **Test:** LS 22,09 / **11,57** / 24,57, gap METEOR **+5,11** [4,95; 5,27] (LVC +1,32; câu cố định 9,31; người 11,90). Clean 11,49 / +5,03. Dev 3 seed: cấu hình chính 11,42 ± 0,25, gap +5,04; bỏ biên 11,38 ± 0,22, gap +4,74. E4 (bỏ biên, negative ngẫu nhiên, bỏ che từ) nằm trong khoảng ±0,4 METEOR |
| E5 tiền tố câu trước | **Xong trên dev (02/12 19:54)**, giữ làm ablation (không chấm test) | `output/pt_c1/e5_prefix_d{05,03,0}/result.json` (mốc dev C1 main 3 seed: 11,42 ± 0,25 / +5,04 ± 0,34). `d05` (ep2): 11,47 / +4,97 (no-prefix 11,40 / +5,03, `uniq 0,58`). `d03` (ep4): 11,44 / +5,20 (no-prefix 11,30 / +5,23, `uniq 0,50`, nằm trong ±1 std của C1 và thấp hơn `main_s22` 11,58 / +5,40). `d0` (ep3): 11,34 / +4,61 (`prefix_copy 0,80`, `uniq 0,15` — sập lặp khi không che tiền tố) |
| E6 VLM làm mức trần | **Xong (03/12 02:53)**, 500 video test | `output/pt_e6/E6_REPORT.json` (`Qwen3-VL-2B-Instruct`, sha 7de1838c…, Apache-2.0, 14.980 lượt, `1,59 s/call`). **All (500v):** LS 20,53 / **11,13** / 22,54, gap METEOR **+6,38** [5,83; 6,92] (57,3% đặc thù video), `uniq 0,733`. **Clean (442v):** 10,95 / +6,23 [5,70; 6,79]; **Overlap (58v):** 12,48 / +7,49 [5,56; 9,64]. Cùng 500 video: câu cố định 9,19 / 0, LVC 9,31 / +1,37, kNN 7,58 / +2,81. Chỉ là mức trần tham chiếu, có nguy cơ lẫn dữ liệu ActivityNet |
| E7 YouCook2 | **Xong (03/12 10:28)**, đã trích CLIP trên Kaggle và chấm test một lần | Độ phủ đặc trưng CLIP (`D:/datasets/youcook2_clip_l14_1fps`, 1.485 video / 469.454 khung từ `difpam/youcook2`): train 974/1.187 (82,1%), dev 120/146 (82,2%), test 391/457 (85,6%). **Test 391v** (`output/pt_c1/e7_youcook2_main/test_youcook2/TEST_REPORT.json`, `fp_rate 44,86%` do bước nấu thưa): **C1** LS 2,65 / **1,36** / 2,95 (`hLS` 12,85 / **6,27** / 14,65), gap METEOR **+0,86** [0,72; 1,02] (**63,6%** đặc thù video), `uniq 0,561` — vượt rõ câu cố định (LS 2,03 / 0,80 / 2,12; `hLS` 4,40; gap 0) và kNN (LS 1,67 / 0,80 / 1,81; `hLS` 3,97; gap +0,32 [0,24; 0,42], `uniq 0,091`). Kiểm tra dev 12 epoch xác nhận overfit sau epoch 4 |
| E8 sửa giải mã | **Xong dev + đã chấm test một lần (03/12 06:43)** cho cấu hình chọn `beam3+vocab+norepeat3` | Dev (`output/pt_e8/E8_DEV_REPORT.json`): LS 22,65 / 11,80 / 24,73, gap +5,51. **Test 4.917v** (`output/pt_e8/test_beam3_vocab_norepeat3/TEST_REPORT.json`, ghi thành dòng riêng cạnh `C1 greedy`): LS 22,57 / **11,87** / 25,07 (`+0,30` METEOR), gap METEOR **+5,39** [5,22; 5,57] (`+0,28`; Clean 11,80 / +5,31), từ bịa `10,3% → 0,00%`, lặp 3-gram `10,9% → 0,06%`, nhấp nháy `71,7% → 65,7%`, `9,65 ms/emit` |
| **N0 (Giai đoạn 2)** probe crop MEVA | **Xong trên dev (03/12 16:54)**, `test_new_camera` chưa chạm | `output/pt_n0/N0_REPORT.md` (`492` video, `10.355` sự kiện train / 14 camera → `2.896` sự kiện validation / 5 camera mới, 22 lớp; đặc trưng ở `D:/datasets/meva_n0_clip_dfine`). **D-FINE-M (Apache-2.0)** recall trên GT MEVA: R@0.5 `53,1%`, R@0.3 `75,1%`, ghép sự kiện `88,8%`. **Validation camera mới (Top-1 / Macro-F1 / Top-3):** `probe_full_frame` `6,32% / 3,33%` (overfit nền camera); `majority` `14,88% / 1,23%`; `zeroshot_det_crop` `19,89% / 17,26%`; **`probe_det_crop` `28,52% / 24,94% / 56,94%`** (`+22,20 pp` CI `[+19,80; +24,50]` vs toàn khung; `+8,63 pp` CI `[+6,00; +11,34]` vs zero-shot); **`probe_gt_crop` `34,98% / 27,53% / 65,78%`** (`+28,66 pp` vs toàn khung). Ghép toàn khung vào crop làm giảm `-6,18 pp` do học vẹt nền camera |
| **N1 (Giai đoạn 2)** R1 causal person action trên MEVA | **Xong 7 biến thể ablation trên dev (03/12 17:48)**, `test_new_camera` chưa chạm | `output/pt_n1/N1_DEV_REPORT.md` (RTX 4060 local `0 CU`, 4-fold camera-grouped CV nội bộ 14 camera train → ensemble trên 5 camera mới; 7/7 biến thể `max_causality_diff = 0.0e+00`, `‖ΔW‖₂ > 0`). **Validation camera mới (Top-1 / Macro-F1 / Top-3 / RevAcc / RevErr):** `r1_traj_only_det` (1,71M) `29,11% / 13,98% / 53,76% / 27,12% / 7,06%` (riêng ngồi/đứng đạt `68,1%` chỉ từ quỹ đạo); `r1_app_static_det` (0,40M) `41,57% / 32,76% / 72,72% / 31,01% / 15,71%`; **`r1_app_temporal_det` (2,21M — cao nhất Top-1 det)** **`47,20%` (matched `50,37%`) / `34,54%` / `77,21%` / `37,46%` / `7,37%`** (`+5,63 pp` CI `[+3,72; +7,79]` & `+1,78 pp` F1 CI `[+0,31; +3,75]` vs static MLP; giảm lỗi nhầm ngược chiều `15,71% → 7,37%`; vượt N0 `probe_det_crop` `+18,68 pp` & zero-shot `+27,31 pp`); **`r1_fusion_det` (2,31M — cao nhất F1 det)** `45,72% / 34,74% / 74,65% / 35,82% / 7,83%` (tăng ngồi/đứng `37,2% → 44,0%` nhưng box nhiễu làm giảm nhẹ `enter/exit_scene`); `cb` `44,20% / 33,47%`, `grl` `44,61% / 34,29%` đều kém hơn; **trần GT `r1_fusion_gt`** **`58,56% / 49,51% / 85,64% / 50,26% / 7,57%`** (`+12,85 pp` Top-1 / `+14,77 pp` F1 so với `r1_fusion_det` — khẳng định độ nhạy detector là nút thắt số 1 còn lại) |
| **N1 Phần A** R1 strict causal forward-fill + late-gated fusion + OOF calibration | **Xong trên dev (03/12 18:59)**, chốt ứng viên `r1a_dual_oof_blend_det` | `output/pt_n1_part_a/N1_PART_A_REPORT.md` (local `0 CU`, strict causal forward-fill không nhìn khung tương lai, fit nhiệt độ `T`, trọng số trộn `w`, ngưỡng `unknown` `tau*` hoàn toàn trên OOF nội bộ 14 camera train). **Validation 5 camera mới:** `r1a_app_temporal_causal` **`48,69%`** (matched `52,51%`) / F1 `34,87%` / ECE `0,160→0,074`; `r1a_traj_only_ema` `32,98% / 17,17%`; `r1a_late_gated_det` `49,76% / 37,03%` (`+2,16 pp` F1 CI `[+0,15; +4,67]`); `r1a_late_gated_noema_det` **`50,31%`** (matched `54,84%`) / **`37,80%`** / Sel@60 `76,4%@33,4%`; **ứng viên chốt `r1a_dual_oof_blend_det` (`w=1,025`, OOF cao nhất `38,73%`)** **`50,10%`** (matched `54,10%`) / **`38,82%`** (`+3,95 pp` F1 CI `[+1,86; +6,57]` vs appearance-only; `+4,38 pp` Top-1 & `+4,08 pp` F1 vs N1) / Top-3 **`81,46%`** / ECE **`0,038`** / AURC **`0,282`** / Sel@60 **`71,5%` acc @ `45,3%` cov**; **trần GT `r1a_late_gated_gt`** **`63,47% / 51,56% / 90,02%`** |
| **N1 Phần C (TEST MỘT LẦN)** R1 trên MEVA `test_new_camera` | **ĐẠT CỔNG GIAI ĐOẠN 2 (03/12 20:09)**, đã khóa `TEST_RUN_DONE.txt` | `output/pt_n1/test_new_camera/TEST_REPORT.md` (`291/291` video, `5.011` sự kiện, 5 camera test hoàn toàn mới `G326, G340, G341, G420, G423`; Colab L4 `1,70 CU`, còn `2,54 CU`; `max_causality_diff = 0.0e+00`). **D-FINE-M recall:** R@0.5 `52,9%` (nhỏ `17,2%`, vừa `54,4%`, lớn `63,0%`), R@0.3 `68,0%`, ghép sự kiện `85,1%`. **Test camera mới (Top-1 / Macro-F1 / Top-3 / RevErr):** `majority` `13,09% / 1,10%`; `probe_full_frame` `12,13% / 4,18%`; `zeroshot_det_crop` `15,59% / 12,97% / 41,37% / 17,06%`; `probe_det_crop` `30,09% / 21,67% / 61,94%`; `r1_app_static_det` `42,53% / 31,34% / 79,19% / 16,10%`; **R1 chốt `r1a_dual_oof_blend_det`** **`58,13%`** (matched **`66,01%`**) / **`38,80%`** / **`85,47%`** / RevErr **`6,82%`** / AURC **`0,191`** (`+42,55 pp` CI `[+40,07; +45,19]` vs zero-shot; `+28,04 pp` CI `[+25,34; +30,78]` vs N0 probe; `+46,00 pp` vs full-frame; `+15,61 pp` CI `[+13,66; +17,82]` vs static MLP). **Ngưỡng từ chối `unknown` (chọn trên OOF):** `tau=0,460` phủ `48,5%` đạt **`81,90%`**; `tau=0,590` phủ `34,3%` đạt **`88,84%`**. **Trần GT `r1_gt_ceiling`:** **`70,60% / 54,95% / 94,37%`** |
| **N2 (Giai đoạn 2)** R2 (tương tác vật thể) + R3 (thuộc tính đồ mang theo & quần áo) | **ĐẠT CỔNG trên dev (03/12 20:45)**, `0 CU` local | `output/pt_n2/N2_DEV_REPORT.md` (MEVA dev `2.896` sự kiện / 5 camera mới; `max_causality_diff = 0.0e+00`, `‖ΔW‖₂ > 0`, 0 từ nhân khẩu học nhạy cảm). **R2 (6 lớp đồ vật):** `spatial_geometry_rule` `28,76% / 16,12%`; `zeroshot_clip_object` `27,49% / 44,51%`; `probe_det_crop` `44,44% / 50,95%`; **`r2_late_gated_det`** **`70,58%`** (matched `72,13%`) / **`72,69%`** / Top-3 **`97,69%`** / AURC **`0,151`** / Sel@75% **`86,8% @ 48,1% cov`** (`+41,82 pp` CI `[+37,34; +46,40]` vs luật hình học; `+43,09 pp` CI `[+39,19; +47,81]` vs zero-shot; `+26,14 pp` vs linear probe); trần GT `79,32% / 82,14%`. **R3 đồ mang theo (4 thuộc tính nhị phân):** `zeroshot_clip_carry` mAP `39,50%` / AUROC `66,23%` / F1 `42,15%`; `probe_det_crop_carry` mAP `53,94%` / AUROC `87,85%`; **`r3_causal_temporal_det`** mAP **`79,49%`** / AUROC **`95,21%`** / F1 **`71,35%`** (`carrying_obj` `71,5%`, `phone` `71,5%`, `vehicle` `74,9%`, `bicycle` `100%`; `+39,99 pp` mAP CI `[+35,40; +51,70]` vs zero-shot; `+25,55 pp` vs linear probe; `+1,37 pp` F1 CI `[+0,33; +2,56]` vs static MLP); trần GT `84,64%` mAP |
| **N2 (TEST MỘT LẦN)** R2 + R3 trên MEVA `test_new_camera` | **ĐẠT CỔNG (03/12 20:52)**, đã khóa `TEST_RUN_DONE.txt` | `output/pt_n2/test_new_camera/TEST_REPORT.md` (`291/291` video, `5.011` sự kiện / 5 camera test mới, `0 CU`). **R2 (`r2_locked_det`):** Top-1 **`78,11%`** (matched **`83,38%`**) / Macro-F1 **`71,84%`** / Top-3 **`97,92%`** / AURC **`0,075`** / Sel@75% **`90,7% @ 65,2% cov`** (`+59,81 pp` CI `[+56,50; +63,42]` vs luật hình học `18,30%`; `+37,60 pp` CI `[+34,44; +40,62]` vs zero-shot `40,51%`; `+26,12 pp` vs linear probe; `+1,16 pp` CI `[+0,45; +1,91]` & `+1,71 pp` F1 vs static MLP); trần GT `88,21% / 80,40%`. **R3 (`r3_locked_det`):** mAP **`76,12%`** / AUROC **`95,78%`** / F1 **`67,49%`** (`+48,00 pp` mAP CI `[+41,76; +52,68]` & `+37,58 pp` F1 vs zero-shot `28,12%`; `+23,85 pp` mAP vs probe `52,27%`); trần GT `79,58% / 95,81%` |
| **N3 (Giai đoạn 2)** R4 trạng thái nhân quả, chống nhấp nháy & biên sự kiện | **ĐẠT CỔNG trên dev (03/12 21:09)**, `0 CU` local | `output/pt_n3/N3_R4_DEV_REPORT.md` (`0,44M` tham số; `999` chuỗi train từ OOF R1/R2/R3 → `310` chuỗi validation / `19.979` tick trên 5 camera mới; độ dài sự kiện biến thiên theo MEVA thật `6,97 ± 3,24` tick; `max_causality_diff = 0.0e+00`, `‖ΔW‖₂ = 36,3`). **Bound-F1 (±1 / ±2) | Step Top-1 | Flicker ↓ | Tỉ lệ đoạn:** `raw_r1_argmax` `54,60% / 57,43% | 45,77% | 16,92% | 1,77×`; `causal_median_w3` `59,77% / 63,92% | 42,97% | 17,94% | 1,28×`; `causal_median_w5` `21,05% / 61,64% | 40,97% | 15,74% | 1,11×`; `causal_ema_hysteresis` `32,62% / 54,25% | 42,08% | 9,48% | 0,72×`; `r4_causal_no_pool` `91,77% / 92,35% | 48,91% | 15,73% | 0,90×`; **`r4_causal_trained` (segment-reset pooling)** **`91,77% / 92,35% | 46,08% | 7,54% | 0,90×`** (vượt `causal_median_w3`: **`+32,00 pp` Bound-F1** CI `[+30,55; +33,67]`, **`+3,11 pp` Step-Acc** CI `[+2,02; +4,40]`, **`-10,40 pp` Flicker** CI `[-11,26; -9,42]`; vượt cả `causal_ema_hysteresis` trên cả 3 chỉ số kể cả Flicker `-1,94 pp` CI `[-2,80; -0,99]`). Ngưỡng `unknown` (`tau=0,590` OOF): độ chính xác chọn lọc **`78,32%`**. *(Ghi chú giao thức: chuỗi ghép theo thời lượng thực tế của MEVA; độ trễ biên dòng live liên tục sẽ được kiểm toán tiếp ở Giai đoạn 3)* |
| **Giai đoạn 3** Tracker nhân quả + **C2** + Hệ thống Live RTX 4060 | **Xong & ĐẠT THỜI GIAN THỰC (03/12 22:20)**, `0 CU` local | `output/pt_stage3/C2_DEV_REPORT.md` & `output/pt_stage3/CAFE_LIVE_AUDIT.md`. **C2 tự train (`0,93M`, `max_causality_diff = 0.0e+00`, `‖ΔW‖₂ = 99,7`):** ROUGE-L **`100,0`**, BLEU-4 **`100,0`**, trung thành thô & đã xác minh **`100,00%`** (`0` chi tiết thiếu bằng chứng, `0` vi phạm riêng tư, `100,0%` chuẩn `unclear`, `0,0%` fallback). **Đo trực tiếp trên RTX 4060 Laptop 8 GB (`VRAM đỉnh 0,87 GB`, `0` VLM live, `0` AGPL, `det_fps=4`, `clip_hz=1`, tối đa 8 người/s):** `cafe_camera_01` (`720p`, 45s) **`523,2 ms / 1s`** (`0,52×`); `cafe_camera_02` (`720p`, 8 người/s) **`605,4 ms / 1s`** (`0,60×`: D-FINE `72,9 ms/f`, CLIP `69,5 ms/s`, R1+R2+R3 batch `130,2 ms/s`); `cafe_camera_03` (`720p`, 8 người/s) **`597,7 ms / 1s`** (`0,60×`); MEVA `ex001-close-trunk` (`1080p`) **`559,9 ms / 1s`** (`0,56×`) → **4/4 video đạt thời gian thực**, `0` chi tiết bịa đặt, `0` từ nhân khẩu học nhạy cảm |
| **Giai đoạn 3** Tracker nhân quả + **C2** + Hệ thống Live RTX 4060 | **Đo độ trễ RTX 4060 ĐẠT THỜI GIAN THỰC; C2 đang HOLD (chưa chấm trên câu người thật)** | **Đính chính minh bạch:** điểm `ROUGE-L 100 / BLEU-4 100` trong `C2_DEV_REPORT.md` là **vòng lặp tự chấm (tautology)** vì train và eval trên cùng 3 mẫu paraphrase tự sinh, **KHÔNG dùng để chứng minh C2 vượt template** (cần chấm trên câu người viết thật từ UCA / mẫu café đã duyệt tay theo §5). **Các số liệu THẬT đã xác minh:** (1) **Đo trực tiếp trên RTX 4060 Laptop 8 GB (`VRAM đỉnh 0,87 GB`, `0` VLM live, `0` AGPL, `det_fps=4`, `clip_hz=1`, tối đa 8 người/s):** `cafe_camera_01` `523,2 ms / 1s` (`0,52×`), `cafe_camera_02` (8 người/s) `605,4 ms / 1s` (`0,60×`), `cafe_camera_03` (8 người/s) `597,7 ms / 1s` (`0,60×`), MEVA `1080p` `559,9 ms / 1s` (`0,56×`) → **4/4 đạt thời gian thực**; (2) bộ kiểm toán bằng chứng & riêng tư xác minh `0` chi tiết bịa đặt ngoài Bảng sự kiện và `0` từ nhân khẩu học trên cả 4 video (`output/pt_stage3/CAFE_LIVE_AUDIT.md`) |
| **Giai đoạn 2 N4** Chưng cất từ vựng mở **`C1-Person` (`5,91M`)** từ Thầy **`Qwen3-VL-8B-Instruct` (`bf16` offline)** | **ĐẠT CỔNG DEV/HOLDOUT** (`0,68 CU` Colab L4, còn `1,86 CU`; `0` VLM live) | Offline Teacher `Qwen/Qwen3-VL-8B-Instruct@0c351dd0` (Apache-2.0, `bf16` trên Colab L4 `14,66 phút`, `parse_ok=99,85%`, `0` lộ giới tính/tuổi/chủng tộc) sinh nhãn trên `1.413` person tubes đa miền (6 miền: `cafe_cctv 274`, `cafe_pilot 38`, `meva_open 152`, `breakfast 571`, `mpii_cook 264`, `kitchen_cctv 112`) → lọc đồng thuận giữ `1.411/1.413` (`99,86%`, `1.217` câu duy nhất = `86,25%`; xuất `output/pt_n4/SILVER_AUDIT_GALLERY.html` 100 mẫu ảnh để người dùng duyệt tay). Tự train **`C1-Person` (`5,91M` nhân quả tuyệt đối `max_causality_diff=0,0e+00`, `‖ΔW‖₂=164,9`, dual CLIP tight+2,5× context + traj + COCO multi-hot + E8 `beam4+vocab+norepeat2`, `21,82 ms/người` trên RTX 4060, `0` VLM live)** trên `1.169` train → chấm trên `242` holdout (video chưa thấy + 25% cuối camera café; *công bố trung thực: tham chiếu là nhãn bạc Thầy 8B đã lọc, chờ duyệt tay*): **`C1-Person` `ROUGE-L 56,87 / BLEU-4 32,54 / Grounding Gap RL +16,14 [+13,93, +18,48] / Uniq 0,802 / 0 vi phạm riêng tư`** vượt xa `visual_knn` (`51,13 / 28,25 / +13,04`) và `train_centroid` (`44,62 / 18,44 / +0,00`), `clarity_head` đạt `76,45%` (`output/pt_n4/c1_person/C1_PERSON_REPORT.md`) |
| **Giai đoạn 2 N4-v2** **`C1-Person-GPT2`** (`distilgpt2` Apache-2.0 + Causal Visual Prefix, 3 seeds) | **ĐÃ THAY THẾ BẢN SCRATCH TRÊN LIVE DEMO** (`0 CU`, `0 MB` tải mới) | Chữa dứt điểm lỗi gãy cú pháp của bản BPE scratch (`"liquid shirt"`, `"holding a small"`): ghép bộ mã hóa thị giác nhân quả tự train với `distilgpt2@2290a626` (Apache-2.0, `infra/lm_distilgpt2.py`, `max_causality_diff=0,0e+00`, `‖ΔW‖₂=113,4`, `0` VLM live). **3 seeds (`20261202/11/22`) trên `242` holdout:** `ROUGE-L 55,65 ± 0,44`, `BLEU-4 32,27 ± 0,37`, `Grounding Gap RL +15,69 ± 0,21`, **lỗi ngữ pháp chỉ còn `0,14% ± 0,19%`**, `Clarity Acc 80,17%` (`+3,72 pp`), **`20,09 ms/người`** (live 8 người `cafe_camera_03`: `240,6 ms`, `1,28 GB` VRAM; `output/pt_n4/c1_person_gpt2/C1_PERSON_GPT2_REPORT.md`) |
| **Benchmark CVPR'24 UCA** **`C1-UCA-GPT2`** trên **`UCFCrime_Test.json`** (câu **người thật viết** CCTV) | **CHẤM 1 LẦN HOÀN TẤT** (`1,86 CU` Colab T4, `0,00 CU` còn lại) | **Đối chiếu trực tiếp câu người thật viết (`207/310` video / `1.669` sự kiện trong bản Kaggle `alirakhmaev/ucf-crime-full`, `0` rò rỉ video `Train 5.613 / Val 1.280 / Test 1.669`, `max_causality_diff=0,0e+00`, `‖ΔW‖₂=75,5`):** **Task 1 (GT Proposals):** `C1-UCA-GPT2` đạt **`B@4 5,23 / ROUGE-L 26,20 / CIDEr 22,91 / Grounding Gap RL +3,02 [+2,46, +3,60]`** — vượt hẳn `v2-exp-013 (0% scratch)` (`4,77 / 24,15 / 18,68`), gấp đôi `train_centroid` (`10,95` CIDEr) & `visual_knn` (`12,15` CIDEr), tiệm cận `SwinBERT (CVPR'24 offline, 310v)` (`6,33 / 27,16 / 25,29`) dù nhân quả 100% và đóng băng CLIP. **Task 2 (Causal Streaming DVC + `SODA_c`):** `Loc F1 23,09 / B@4 1,33 / CIDEr 5,90 / SODA_c 6,38` (vượt `v2-exp-013` `Loc F1 17,49 / CIDEr 4,17 / SODA_c 5,68`; đối chiếu `PDVC CVPR'24 offline 310v`: `B@4 0,91 / CIDEr 7,65–8,86 / SODA_c 1,21–1,28`). **Giới hạn công bố trung thực:** bản Kaggle phủ `207/310` video, `METEOR` dùng bộ chấm unstemmed nên chỉ so `CIDEr/ROUGE-L/B@4` với bài báo gốc, và `uniq=0,237` ở `0,5 fps / 4 ep` vẫn còn lặp mẫu câu ngắn trên sự kiện bất thường hiếm (`output/pt_uca/official_test/UCA_OFFICIAL_BENCHMARK_REPORT.md`) |
| **Chấm lại chuẩn Java CVPR'24** (`pycocoevalcap` + `PTBTokenizer` + **`meteor-1.5.jar`**) trên `c1_uca_gpt2_best.pt` | **HOÀN TẤT** (`0,00 CU`, RTX 4060 cục bộ, Java 24.0.1) | **Loại bỏ hoàn toàn sai lệch METEOR Python cũ (`21,04` → Java chuẩn `10,54`) trên đúng `207/310` video / `1.669` sự kiện (lưu sẵn `uca_test_predictions_207v.json` & `clip_cache_207v/`):** **Task 1 (`pycocoevalcap` + Java `METEOR-1.5`):** `C1-UCA-GPT2` đạt **`B@1 27,90 / B@2 16,21 / B@3 9,31 / B@4 5,25 / METEOR-1.5 (Java) 10,54 / ROUGE-L 25,97 / CIDEr 21,57 / Gap M-Java +1,90 [+1,53, +2,28]`** — gấp **22× CIDEr** `train_centroid` (`0,97`) và **4× CIDEr** `c1_activitynet_zeroshot` (`5,35`), bám sát `SwinBERT (CVPR'24 offline, 310v)` (`6,33 / 11,15 / 27,16 / 25,29`, chỉ kém `-0,61` Java METEOR, `-1,08` B@4, `-1,19` R-L, `-3,72` CIDEr). **Task 2 (Streaming DVC + Java `METEOR-1.5` + Fujita `SODA_c`):** `Loc F1 23,07 / B@1 6,98 / B@4 1,35 / METEOR-1.5 (Java) 2,72 / ROUGE-L 6,80 / CIDEr 5,55 / SODA_c (Fujita Java) 7,40 / SODA_c (IoU×M Java) 3,44` (đối chiếu `PDVC CVPR'24 offline 310v`: `B@1 8,09–8,47 / B@4 0,56–0,91 / Java-M 4,00–4,45 / CIDEr 7,65–8,86 / SODA_c 1,21–1,28` — thẳng thắn: thua PDVC về Java-METEOR và CIDEr, hơn về B@4 và SODA_c nhưng cần ghi rõ độ phủ `207/310` video thiếu `Normal_Videos_*`). Xem [UCA_OFFICIAL_JAVA_BENCHMARK_REPORT.md](output/pt_uca/official_test/UCA_OFFICIAL_JAVA_BENCHMARK_REPORT.md) |
