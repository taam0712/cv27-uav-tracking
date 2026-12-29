# CV-27: Phát hiện và Theo dõi Đối tượng từ Video UAV khi Camera Chuyển động

Dự án Bài tập lớn học phần **Thị giác máy tính (CNTT 18-02)** — Nhóm 16 (Nguyễn Hải Nam – STT 27 & Đinh Thành Tâm – STT 36).

## Kiến trúc & Phạm vi Thực nghiệm
* **Bộ phát hiện (Detector):** `YOLOv8s` / `YOLOv11s` tinh chỉnh trên `VisDrone2019-MOT` (5 lớp MOT chuẩn: `pedestrian, car, van, truck, bus`).
* **Theo dõi & Đề xuất cải tiến (Mức 1):**
  * **Downscaled + Adaptive GMC:** Ước lượng phép biến đổi affine $2\times 3$ trên ảnh thu nhỏ `0.5×` và tự động bỏ qua warp nặng khi độ dịch chuyển nền nhỏ hơn ngưỡng $\tau$ → tăng `FPS` nhưng giữ nguyên độ ổn định ID.
  * **Buffered IoU (BIoU):** Nới nhẹ khung khớp cho vật thể nhỏ trên UAV sau khi bù GMC → giảm lỗi `IoU = 0` và giảm `IDSW`.
* **Thực nghiệm mở rộng (Mức 1 + Mức 2):**
  * **Ablation Study:** `ByteTrack` → `+ GMC` → `+ Adaptive/Downscaled GMC` → `+ BIoU` (và đối chứng `OC-SORT`, `BoT-SORT`).
  * **Stress-test rớt khung hình:** `30 FPS` (stride 1) → `15 FPS` (stride 2) → `10 FPS` (stride 3).
  * **Cross-Dataset Generalization:** Kiểm thử chéo (không train lại) trên 5–10 chuỗi camera chuyển động mạnh của **UAVDT**.
  * **Video Demo so sánh song song:** Tắt CMC vs. Bật CMC đề xuất, kèm đuôi quỹ đạo và thanh cường độ dịch chuyển camera.

---

## Cấu trúc thư mục
```text
cv27_uav_tracking/
├── README.md
├── requirements.txt
├── configs/
│   └── visdrone_mot.yaml               # Cấu hình dataset YOLO (5 lớp MOT chuẩn)
├── src/
│   ├── __init__.py
│   ├── gmc.py                          # Global Motion Compensation (SparseOptFlow, ORB, Adaptive/Downscaled)
│   └── tracker_proposed.py             # Kalman + GMC Warp + 2-Stage BYTE + Buffered IoU (BIoU)
├── scripts/
│   ├── 01_prepare_visdrone.py          # Chuyển VisDrone2019-MOT -> YOLO format & MOTChallenge GT
│   ├── 02_eda_and_motion_split.py      # EDA (kích thước, lớp, che khuất) + tách nhóm camera tĩnh/động
│   ├── 03_train_detector.py            # Zero-shot & Fine-tune YOLOv8s/v11s (640 vs 960/1280)
│   ├── 04_run_tracking_benchmark.py    # Cache detection + chạy các tracker, Stress-test & UAVDT
│   ├── 05_evaluate_mot.py              # Chấm MOTA, IDF1, IDSW, FP, FN, FPS & xuất bảng LaTeX
│   └── 06_render_side_by_side_demo.py  # Xuất video song song (No CMC vs Proposed) + ảnh frame-by-frame
└── notebooks/
    └── CV27_Kaggle_Pipeline.ipynb      # Notebook chạy trọn gói trên Kaggle / Google Colab GPU
```

---

## Hướng dẫn chạy nhanh (Local hoặc Kaggle/Colab)

### 0. Cài đặt môi trường
```bash
pip install -r requirements.txt
```

### 1. Giai đoạn 1 — Chuẩn bị dữ liệu & EDA
Tải `VisDrone2019-MOT` từ [github.com/VisDrone/VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset) vào thư mục `data/VisDrone2019-MOT/`, sau đó chạy:
```bash
python scripts/01_prepare_visdrone.py --visdrone-root data/VisDrone2019-MOT --out-root data/processed --train-stride 2
python scripts/02_eda_and_motion_split.py --visdrone-root data/VisDrone2019-MOT --out-dir outputs/eda
```

### 2. Giai đoạn 2 — Huấn luyện & Đóng băng Detector
```bash
# Kiểm tra mốc Zero-shot COCO
python scripts/03_train_detector.py --mode zero-shot --model yolov8s.pt --data configs/visdrone_mot.yaml --imgsz 640

# Fine-tune độ phân giải 640 và 960
python scripts/03_train_detector.py --mode train --model yolov8s.pt --data configs/visdrone_mot.yaml --imgsz 640 --epochs 30 --batch 16
python scripts/03_train_detector.py --mode train --model yolov8s.pt --data configs/visdrone_mot.yaml --imgsz 960 --epochs 30 --batch 8
```

### 3. Giai đoạn 3 & 4 — Tracking Baseline, Cải tiến (Mức 1), Stress-test & UAVDT (Mức 2)
```bash
# Chạy toàn bộ Ablation Study trên VisDrone2019-MOT-test-dev (30 FPS gốc)
python scripts/04_run_tracking_benchmark.py \
  --weights runs/detect/visdrone_yolov8s_960/weights/best.pt \
  --seq-dir data/VisDrone2019-MOT/VisDrone2019-MOT-test-dev/sequences \
  --cache-dir outputs/detections_cache/visdrone_test_dev \
  --out-dir outputs/tracks/visdrone_test_dev_fps30 \
  --methods bytetrack gmc_sparse gmc_orb proposed_adaptive_gmc proposed_full_biou \
  --imgsz 960 --fps-stride 1

# Stress-test rớt khung hình (15 FPS: stride=2, 10 FPS: stride=3) — dùng lại detection đã cache!
python scripts/04_run_tracking_benchmark.py --seq-dir data/VisDrone2019-MOT/VisDrone2019-MOT-test-dev/sequences --cache-dir outputs/detections_cache/visdrone_test_dev --out-dir outputs/tracks/visdrone_test_dev_fps15 --methods bytetrack gmc_sparse proposed_full_biou --fps-stride 2
python scripts/04_run_tracking_benchmark.py --seq-dir data/VisDrone2019-MOT/VisDrone2019-MOT-test-dev/sequences --cache-dir outputs/detections_cache/visdrone_test_dev --out-dir outputs/tracks/visdrone_test_dev_fps10 --methods bytetrack gmc_sparse proposed_full_biou --fps-stride 3
```

### 4. Đánh giá định lượng & xuất bảng LaTeX cho Overleaf
```bash
python scripts/05_evaluate_mot.py \
  --gt-dir data/processed/mot_gt/test-dev \
  --pred-root outputs/tracks/visdrone_test_dev_fps30 \
  --motion-csv outputs/eda/camera_motion_split.csv \
  --out-dir outputs/eval/fps30
```

### 5. Giai đoạn 5 — Xuất Video Demo so sánh song song & ảnh báo cáo
```bash
python scripts/06_render_side_by_side_demo.py \
  --seq-dir data/VisDrone2019-MOT/VisDrone2019-MOT-test-dev/sequences/uav0000009_03358_v \
  --left-track outputs/tracks/visdrone_test_dev_fps30/bytetrack/uav0000009_03358_v.txt \
  --right-track outputs/tracks/visdrone_test_dev_fps30/proposed_full_biou/uav0000009_03358_v.txt \
  --motion-log outputs/tracks/visdrone_test_dev_fps30/proposed_full_biou/motion_uav0000009_03358_v.csv \
  --out-video outputs/demos/compare_uav0000009.mp4 \
  --snapshot-dir outputs/demos/snapshots_uav0000009
```
