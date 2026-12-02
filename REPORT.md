# CrackSeg Inspector — Ứng dụng phân đoạn và đánh giá mức độ vết nứt bề mặt

## 1. Ý tưởng

**CrackSeg Inspector** là ứng dụng thị giác máy tính (Instance Segmentation) hỗ trợ **kỹ sư bảo trì công trình và quản lý hạ tầng cầu đường** kiểm tra nhanh bề mặt tường bê tông và mặt đường từ ảnh chụp hoặc video khảo sát. Thay vì chỉ vẽ khung bao (bounding box), ứng dụng phân đoạn chính xác vùng vết nứt theo từng pixel, tính **tỷ lệ diện tích bề mặt bị nứt (%)**, ước lượng **bề rộng lớn nhất/trung bình** và **chiều dài vết nứt**, sau đó tự động phân loại mức độ hư hại thành 4 cấp (**An toàn / Nhẹ / Trung bình / Nghiêm trọng**) kèm khuyến nghị bảo trì.

- **Người dùng và tình huống:** Kỹ sư hiện trường hoặc ban quản lý tòa nhà cần sàng lọc nhanh hàng chục ảnh/đoạn video khảo sát tường và mặt đường để ưu tiên xử lý các vị trí hư hại nặng trước.
- **Chỉ số đánh giá và ngưỡng "dùng được":** Trong bài toán bảo trì an toàn, **bỏ sót vết nứt (False Negative) tốn kém hơn báo nhầm (False Positive)** vì kỹ sư luôn có thể rà soát lại các ảnh bị cảnh báo. Do đó ứng dụng đặt mục tiêu đạt **Pixel Recall ≥ 0.80** và **Global Mask IoU ≥ 0.55** (cùng **Image-level Recall ≥ 0.95**) trên tập `test` độc lập chưa từng thấy.

## 2. Dữ liệu (data card)

- **Nguồn dữ liệu và khai báo trung thực:** Sử dụng 100% bộ dữ liệu công khai **`crack-seg`** từ Ultralytics ([docs.ultralytics.com/datasets/segment/crack-seg](https://docs.ultralytics.com/datasets/segment/crack-seg/), nguồn gốc từ cộng đồng Roboflow Universe, giấy phép **CC BY 4.0** theo tài liệu Ultralytics). Bài làm **không tự chụp thêm ảnh ngoài thực tế**; phần tự thực hiện ở khâu dữ liệu bao gồm viết pipeline kiểm toán thống kê đầy đủ, kiểm tra rò rỉ/trùng lặp xuyên split bằng thuật toán băm **MD5** và **Average Hash (aHash 8×8)**, và trực quan hóa kiểm tra nhãn tập `test` bằng mắt.
- **Quy mô và cấu trúc nhãn:** Bài toán 1 lớp duy nhất (`0: crack`), nhãn dạng polygon YOLO-seg chuẩn hóa `[0, 1]`, toàn bộ ảnh có độ phân giải `416 × 416`. Chi tiết ghi trong `docs/dataset-audit.txt`:
  - `train`: **3.717 ảnh** · 4.893 polygon vết nứt · 0 ảnh nền sạch (không nứt).
  - `val`: **200 ảnh** · 249 polygon vết nứt · 1 ảnh nền sạch.
  - `test`: **112 ảnh** · 148 polygon vết nứt · 0 ảnh nền sạch.
- **Chia dữ liệu và kiểm tra rò rỉ:** Giữ nguyên ba tập tách biệt `train / val / test` ngay từ đầu; khóa hoàn toàn tập `test` và chỉ dùng `val` để chọn mô hình cùng ngưỡng confidence. Kết quả kiểm toán (`docs/dataset-audit.txt`) ghi nhận **0 ảnh trùng MD5** và **0 ảnh gần trùng aHash** giữa cả ba cặp (`train vs test`, `train vs val`, `val vs test`). Tuy nhiên, vì bộ dữ liệu tải sẵn không kèm metadata về buổi chụp hay địa điểm công trình, không thể khẳng định tuyệt đối 100% các nguồn ảnh khác công trình — giới hạn này được ghi nhận trung thực trong báo cáo.
- **Soát nhãn và quyền riêng tư:** Đã xuất lưới ảnh `test` kèm mask Ground Truth (`docs/audit_test_labels.png`) để kiểm tra định dạng tọa độ polygon và độ khớp nhãn. Toàn bộ ảnh chỉ chụp bề mặt bê tông/tường/mặt đường, không chứa khuôn mặt, con người hay biển số xe nên không vi phạm quyền riêng tư.

![Kiểm tra trực quan nhãn Ground Truth trên tập test](docs/audit_test_labels.png)

## 3. Model và train

- **Bài toán và mô hình:** Instance Segmentation với **`yolo11n-seg.pt`** (fine-tune từ trọng số pretrained COCO-seg của Ultralytics YOLO11).
- **Cấu hình huấn luyện chính:** `imgsz=640`, `epochs=40`, `batch=16`, `patience=15`, `seed=42`, AMP mixed precision, sử dụng bộ augmentation chuẩn của Ultralytics (Mosaic, lật ngang, biến đổi sáng/màu HSV để tăng khả năng chống chịu điều kiện ánh sáng bề mặt khác nhau).
- **Lý do chọn cấu hình:**
  - Chọn `imgsz=640` (cao hơn kích thước ảnh gốc `416×416`) để giữ chi tiết các đường nứt mảnh ở lớp feature map và prototype mask.
  - Chọn biến thể **`yolo11n-seg`** (sau khi so sánh công bằng với `yolo11s-seg` trên tập `val` ở Mục 6) vì dung lượng nhẹ chỉ **6.04 MB** (lưu trực tiếp trong Git, dưới ngưỡng 50 MB) và tốc độ suy luận trên CPU laptop đạt ~98.8–138.3 ms/ảnh, phù hợp chạy ứng dụng web local không cần GPU mạnh.
- **Môi trường và thời gian train:** Huấn luyện trên **Kaggle GPU (Tesla T4)** thông qua notebook `notebooks/train_crack_seg_kaggle.ipynb`, thời gian huấn luyện là **27.73 phút** cho 40 epoch.
- **Log và trọng số:**
  - Log từng epoch: [`docs/train-log.csv`](docs/train-log.csv) (đường cong học tập tại [`docs/train-curves.png`](docs/train-curves.png)).
  - Trọng số tốt nhất theo `val`: [`models/final.pt`](models/final.pt) (`6.04 MB`).
  - Ngưỡng confidence chốt trên `val`: [`models/conf.txt`](models/conf.txt) (`0.10`, chọn theo **Pixel F2-score** cao nhất trên tập `val` để ưu tiên không bỏ sót vết nứt).

![Đường cong huấn luyện yolo11n-seg qua 40 epoch](docs/train-curves.png)

## 4. Đo trung thực

Sau khi chốt hoàn toàn mô hình `models/final.pt` (`yolo11n-seg`) và ngưỡng `conf = 0.10` (từ `models/conf.txt`) trên tập `val`, mô hình được đánh giá **1 lần duy nhất** trên toàn bộ **112 ảnh `test`** độc lập. Log đầy đủ lưu tại [`docs/test-metrics.txt`](docs/test-metrics.txt) và kết quả từng ảnh lưu tại [`docs/test-per-image.csv`](docs/test-per-image.csv).

Kết quả test: Mask mAP50 = 0.6191

| Chỉ số trên tập `test` (112 ảnh, `conf = 0.10`, `imgsz = 640`) | Giá trị |
|---|---:|
| **Mask mAP50** (Ultralytics) | **0.6191** |
| **Mask mAP50-95** (Ultralytics) | 0.2127 |
| **Box mAP50** (Ultralytics) | 0.7412 |
| **Global Mask IoU** (tại `conf = 0.10`) | **0.5881** |
| **Mean Image Mask IoU** (tại `conf = 0.10`) | 0.5970 |
| **Pixel Recall / Pixel Precision** (tại `conf = 0.10`) | **0.8141** / 0.6794 |
| **Pixel F1 / Pixel F2** (tại `conf = 0.10`) | 0.7407 / 0.7831 |
| **Crack Area Ratio MAE** (sai số đo % diện tích nứt) | **0.7985 điểm %** |
| **Image-level Detection Recall** (`TP=111, FN=1, FP=0, TN=0`) | **0.9911 (111/112)** |

Kết quả đạt cả ba tiêu chí mục tiêu ban đầu (`Pixel Recall = 0.8141 ≥ 0.80`, `Global Mask IoU = 0.5881 ≥ 0.55`, `Image-level Recall = 0.9911 ≥ 0.95`).

### Phân tích 4 lỗi thật trên tập `test`

Toàn bộ danh sách lỗi nằm trong [`docs/errors/errors_summary.csv`](docs/errors/errors_summary.csv). Dưới đây là phân tích 4 lỗi tiêu biểu nhất (màu xanh lá = TP, đỏ = FP, vàng = FN):

1. **Lỗi 1 — Bỏ sót hoàn toàn (`FN_Missed`, `1839.rf...jpg`, IoU = 0.000, Recall = 0.000):**
   Đây là ca bỏ sót hoàn toàn duy nhất trên 112 ảnh test. Bề mặt tường có vết ố/bong tróc loang mờ dạng mảng (spalling, tương phản rất thấp) thay vì khe nứt dạng đường tuyến sắc nét. Vì tập train chủ yếu chứa khe nứt tuyến tính tối màu, mô hình không nhận ra vùng bong tróc này.
   ![Lỗi 1 - Bỏ sót vết bong tróc mờ tương phản thấp](docs/errors/error_01_FN_Missed.png)

2. **Lỗi 2 — Bỏ sót khe nứt dọc mờ + lệch phạm vi trên nền có vệt chảy nước (`FN_Missed`, `1921.rf...jpg`, IoU = 0.081, Recall = 0.173, Precision = 0.131):**
   Bề mặt bê tông cũ có nhiều vệt chảy nước thẳng đứng gây nhiễu nền mạnh. Mô hình bỏ sót hoàn toàn đường nứt dọc mảnh sát mép phải (vùng vàng), đồng thời ở khe ngang giữa dưới mô hình vẽ kéo dài dọc theo đường nứt thực tế trong khi nhãn Ground Truth chỉ khoanh một đoạn ngắn (bị tính thêm FP đỏ).
   ![Lỗi 2 - Nhiễu vệt nước dọc và bỏ sót khe nứt mép phải](docs/errors/error_02_FN_Missed.png)

3. **Lỗi 3 — Mask phình dày hơn vết nứt mảnh & báo nhầm mép tường (`FP_OverPred`, `3306.rf...jpg`, IoU = 0.189, Recall = 0.942, Precision = 0.191):**
   Mô hình bắt trúng gần như toàn bộ vết nứt mảnh cắt ngang (`Recall = 0.942`), nhưng mask đầu ra dày hơn nhãn GT vì prototype mask của YOLO11-seg có độ phân giải thấp (`160×160`) khó ôm sát vết nứt rộng 1–2 px. Đồng thời, do chọn ngưỡng thấp `conf = 0.10` và tập train thiếu ảnh nền sạch, mô hình báo nhầm thêm đường bóng mép tường ở góc dưới bên phải (làm diện tích dự đoán tăng từ `0.79%` lên `3.92%`).
   ![Lỗi 3 - Mask dày hơn vết nứt mảnh và báo nhầm mép tường](docs/errors/error_03_FP_OverPred.png)

4. **Lỗi 4 — Nhiễu nhãn GT thiếu nhánh phụ & mask artifact (`Low_IoU`, `1794.rf...jpg`, IoU = 0.226, Recall = 0.807, Precision = 0.239):**
   Trên ảnh trụ bê tông gồ ghề, mắt thường thấy rõ nhiều nhánh nứt ngang và dọc ở mép trên và bên phải, nhưng nhãn GT chỉ gắn cho duy nhất 1 nhánh dọc bên trái (`2.59%`). Mô hình phân đoạn cả nhánh chính lẫn các nhánh phụ (`8.76%`), đồng thời xuất hiện các đường nối polygon mảnh giữa những cụm mask rời nhau.
   ![Lỗi 4 - Dự đoán thêm nhánh nứt phụ và artifact polygon](docs/errors/error_05_Low_IoU.png)

### Giới hạn của phép đo
- Tập `test` chỉ gồm **112 ảnh** và **không có ảnh bề mặt nguyên vẹn (`0` ảnh nền sạch, `TN = 0`)**, nên chưa đo được tỷ lệ báo nhầm (False Positive Rate) khi người dùng chụp tường hoàn toàn không có vết nứt.
- Do đầu ra prototype mask của YOLO-seg bị downscale 4× và vết nứt thường rất mảnh, chỉ số `Mask mAP50-95` (`0.2127`) thấp hơn nhiều so với `Mask mAP50` (`0.6191`) và `Box mAP50` (`0.7412`).

## 5. App

Ứng dụng **CrackSeg Inspector** được xây dựng theo kiến trúc 3 lớp tách biệt (đọc ngưỡng mặc định từ `models/conf.txt`):
1. **Lớp Model (`models/final.pt`):** Chạy `yolo11n-seg` trích xuất polygon mask ở đúng độ phân giải ảnh gốc (~138.3 ms/ảnh cả đo & vẽ trên CPU laptop).
2. **Lớp Luật & Đo đạc (`src/analyzer.py`):**
   - Tính **tỷ lệ diện tích vết nứt (%)**, **số lượng vết nứt**, **chiều dài ước lượng (px)** từ chu vi contour, và **bề rộng lớn nhất / trung bình (px)** bằng thuật toán **Euclidean Distance Transform** (`cv2.distanceTransform`). Hỗ trợ nhập tỷ lệ `px/cm` để quy đổi sang `mm` và `cm`.
   - Áp dụng luật phân cấp mức độ hư hại và khuyến nghị bảo trì: **SAFE** (`area < 0.05%`), **LOW** (`0.05–0.8%` và `maxW < 12 px`), **MEDIUM** (`0.8–2.5%` hoặc `12 ≤ maxW < 24 px`), **HIGH** (`area ≥ 2.5%` hoặc `maxW ≥ 24 px` hoặc `≥ 5` vết nứt).
   - Trên video, áp dụng bộ lọc chống nhấp nháy **`AlertHysteresis(N=3, M=5)`** (chỉ bật cảnh báo sau 3 frame liên tiếp có nứt, tắt sau 5 frame sạch liên tiếp — thử nghiệm giảm số lần bật/tắt chập chờn từ 4 lần xuống còn 2 lần chuyển trạng thái ổn định).
3. **Lớp Giao diện Web (`src/app.py`, Gradio):** Gồm 3 tab: **Kiểm tra 1 ảnh** (có sẵn 6 ảnh mẫu trong `sample_inputs/`), **Kiểm tra hàng loạt & xuất báo cáo CSV** (tự xếp hạng ảnh từ `HIGH` xuống `SAFE`), và **Kiểm tra Video chống nhấp nháy**.

Demo: docs/demo/demo.gif

Bộ demo đầy đủ lưu trong thư mục `docs/demo/` gồm GIF tổng quan (`docs/demo/demo.gif`) và 6 ảnh kết quả chạy thật trên cả **ca đúng** (`01_demo_good_case.png`, `02_demo_moderate_case.png`), **ca khó** (`03_demo_hard_case.png`), **ca sai trung thực** (`04_demo_error_fn_case.png`, `05_demo_error_fp_case.png`), cùng bảng phân loại hàng loạt (`06_demo_batch_triage.png`).

![Demo CrackSeg Inspector - Ca đúng, ca khó, ca sai và phân loại hàng loạt](docs/demo/demo.gif)

## 6. Thử nghiệm thêm (tuỳ chọn)

### 6.1. So sánh công bằng `yolo11n-seg` vs `yolo11s-seg` trên cùng tập `val`

Giữ nguyên toàn bộ dữ liệu (`crack-seg`, 3.717 train / 200 val), `imgsz=640`, `epochs=40`, `batch=16`, `seed=42`, chỉ thay đổi duy nhất 1 biến là kích thước mô hình (`n` vs `s`). Log đầy đủ lưu tại [`docs/experiments-val.csv`](docs/experiments-val.csv):

| Thí nghiệm | Model | Dung lượng | Train (T4) | Val Box mAP50 | Val Mask mAP50 | Val Mask mAP50-95 | Tốc độ GPU | Tốc độ CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `exp1_yolo11n_seg` *(chọn)* | `yolo11n-seg.pt` | **5.76 MB** | 27.73 phút | **0.7916** | 0.6341 | **0.2233** | **13.3 ms** | **98.8 ms** |
| `exp2_yolo11s_seg` | `yolo11s-seg.pt` | 19.56 MB | 42.65 phút | 0.7915 | **0.6406** | 0.2170 | 22.5 ms | 226.1 ms |

**Kết luận chọn mô hình trên `val`:** Dù `yolo11s-seg` lớn gấp **3.4×** và chạy chậm hơn **2.3×** trên CPU (`226.1 ms` vs `98.8 ms`), `val Mask mAP50` chỉ nhỉnh hơn `+0.0065` trong khi `val Mask mAP50-95` lại giảm `-0.0063`. Vì vậy nhóm giữ **`yolo11n-seg`** để vừa đảm bảo chất lượng mask chặt vừa chạy mượt trên máy laptop không có GPU mạnh.

### 6.2. Quét ngưỡng Confidence trên tập `val`

Quét 9 mức ngưỡng từ `0.10` đến `0.60` trên 200 ảnh `val` ([`docs/val-threshold-sweep.csv`](docs/val-threshold-sweep.csv)):
- Tại `conf = 0.10`: **Pixel F2 đạt đỉnh `0.8036`** (`Pixel Recall = 0.8312`, `Image Recall = 1.0000`, `Global Mask IoU = 0.6200`) → được chọn làm ngưỡng khóa trong `models/conf.txt`.
- Tại `conf = 0.30`: `Global Mask IoU` đạt đỉnh `0.6267` và `Pixel Precision` tăng lên `0.7332`, nhưng `Pixel Recall` giảm xuống `0.8119` và bắt đầu xuất hiện ca bỏ sót ảnh (`Image Recall = 0.9950`).

![Đường cong quét ngưỡng Confidence trên tập Validation](docs/val-threshold-curve.png)

## 7. Hạn chế và bước tiếp

### Hạn chế khi đưa ra ngoài thực tế
1. **Dễ báo nhầm trên tường sạch có cạnh/bóng đổ:** Do tập train không có ảnh nền sạch (`0` ảnh không nứt) kết hợp với ngưỡng `conf = 0.10`, ứng dụng dễ nhận nhầm đường ron gạch, dây điện, mép tường hoặc vệt bóng tối là vết nứt.
2. **Đo bề rộng bị phình ở vết nứt siêu mảnh:** Prototype mask độ phân giải `160×160` làm bề rộng ước lượng theo pixel của vết nứt 1–2 px bị phóng đại so với thực tế; đồng thời app chưa tự động quy đổi sang `mm` nếu người dùng không nhập thủ công tỷ lệ `px/cm`.
3. **Bỏ sót hư hại dạng mảng (bong tróc / thấm ố mờ):** Mô hình học đặc trưng vết nứt dạng đường tuyến, nên chưa phù hợp phát hiện các mảng bong tróc tương phản thấp như Lỗi 1.

### Nếu có thêm 1 tuần, sẽ cải tiến gì?
1. **Bổ sung 300–500 ảnh nền sạch (hard negatives)** gồm tường sạch, gạch lát có đường ron, dây điện, vết bóng đổ vào `train` và 50 ảnh nền sạch vào `val/test` để giảm False Positive và đo được tỷ lệ báo nhầm thật.
2. **Thử nghiệm tăng độ phân giải `imgsz=960` hoặc kiến trúc semantic segmentation chuyên cho nét mảnh (SegFormer / UNet++)** và so sánh công bằng trên cùng tập `val` để cải thiện `Mask mAP50-95` và `Crack Area Ratio MAE`.
3. **Tích hợp vật chuẩn ArUco marker** trong khung hình chụp để tự động hiệu chuẩn `px/cm`, giúp xuất trực tiếp bề rộng vết nứt theo chuẩn kỹ thuật xây dựng (`mm`) mà không cần nhập tay.

## 8. Cách chạy lại

Tất cả các lệnh bên dưới chạy từ **thư mục gốc của repo**. Các tệp trọng số và cấu hình đã được lưu sẵn trong repo (không cần tải ngoài Git):
- Trọng số mô hình: `models/final.pt` (`6.04 MB`)
- Ngưỡng confidence đã chốt trên `val`: `models/conf.txt` (`0.10`)
- Dữ liệu: `crack-seg.yaml` (Ultralytics tự động tải về từ nguồn chính thức khi chạy lệnh train/eval)
- Ảnh mẫu để thử nhanh App: `sample_inputs/`

### 1. Tạo môi trường và cài đặt thư viện

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(Trên Windows, nếu gặp giới hạn đường dẫn dài của PyTorch, có thể tạo venv tại `$env:TEMP\ai20k-day18` theo hướng dẫn trong `README.md`.)*

### 2. Chạy ứng dụng Web (CrackSeg Inspector)

```powershell
.\.venv\Scripts\python.exe src/app.py
```

Mở trình duyệt tại `http://127.0.0.1:7860`, chọn ảnh trong `sample_inputs/` hoặc tải ảnh/video bề mặt tường, mặt đường của bạn để kiểm tra.

### 3. Train lại mô hình (khuyến nghị chạy trên GPU)

- **Trên Kaggle GPU:** Mở và chạy toàn bộ notebook [`notebooks/train_crack_seg_kaggle.ipynb`](notebooks/train_crack_seg_kaggle.ipynb) (bật Accelerator GPU T4 + Internet ON).
- **Hoặc chạy từ dòng lệnh (máy có GPU CUDA):**

```powershell
.\.venv\Scripts\python.exe src/train.py --data crack-seg.yaml --model yolo11n-seg.pt --epochs 40 --imgsz 640 --batch 16 --device 0 --seed 42
```

### 4. Đo lại trên tập `test` độc lập

```powershell
.\.venv\Scripts\python.exe src/evaluate.py --weights models/final.pt --conf-file models/conf.txt --data crack-seg.yaml --split test --device cpu
```

### 5. Kiểm tra định dạng bài nộp

```powershell
python verify.py
```
