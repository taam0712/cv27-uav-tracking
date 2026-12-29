# -*- coding: utf-8 -*-
"""
Giai doan 2: Danh gia Zero-shot & Fine-tune Detector (YOLOv8 / YOLOv11) tren VisDrone2019-MOT.
Tu dong ghi ket qua mAP@0.5, mAP@0.5:0.95, Precision, Recall, FPS ra file CSV de dua vao Bang 1 bao cao Overleaf.
"""
import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


def append_result(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    fieldnames = ["run_name", "mode", "model", "imgsz", "mAP50", "mAP50_95", "precision", "recall", "fps"]
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Train & Eval UAV Object Detector (YOLOv8/YOLOv11)")
    parser.add_argument("--mode", choices=["zero-shot", "train", "val"], default="train")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="yolov8s.pt, yolo11s.pt hoac duong dan best.pt")
    parser.add_argument("--data", type=str, default="configs/visdrone_mot.yaml")
    parser.add_argument("--imgsz", type=int, default=960, help="640, 960 hoac 1280 cho vat the nho UAV")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name", type=str, default="")
    parser.add_argument("--result-csv", type=str, default="outputs/detector/detector_results.csv")
    args = parser.parse_args()

    run_name = args.name or f"visdrone_{Path(args.model).stem}_{args.mode}_{args.imgsz}"
    model = YOLO(args.model)

    if args.mode == "train":
        model.train(
            data=args.data,
            imgsz=args.imgsz,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project="runs/detect",
            name=run_name,
            exist_ok=True,
            cos_lr=True,
            mosaic=1.0,
            close_mosaic=10,
            hsv_h=0.015,
            hsv_s=0.6,
            hsv_v=0.4,
            degrees=5.0,
            scale=0.5,
        )
        best_pt = Path("runs/detect") / run_name / "weights" / "best.pt"
        eval_model = YOLO(str(best_pt))
    else:
        eval_model = model

    metrics = eval_model.val(
        data=args.data,
        imgsz=args.imgsz,
        split="val",
        device=args.device,
        verbose=True,
    )

    inf_ms = float(metrics.speed.get("inference", 0.0)) + float(metrics.speed.get("postprocess", 0.0))
    fps = 1000.0 / inf_ms if inf_ms > 0 else 0.0

    row = {
        "run_name": run_name,
        "mode": args.mode,
        "model": args.model,
        "imgsz": args.imgsz,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "fps": round(fps, 2),
    }
    append_result(Path(args.result_csv), row)
    print("\n=== KET QUA DETECTOR DA LUU ===")
    print(row)


if __name__ == "__main__":
    main()
