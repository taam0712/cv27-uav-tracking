# -*- coding: utf-8 -*-
"""
Giai doan 3 & 4: Chay thuc nghiem Tracking (Baseline, Ablation Study, Stress-Test 30/15/10 FPS, Cross-Dataset UAVDT).
  - Chay YOLO detector 1 lan duy nhat va cache ket qua (outputs/detections_cache/)
    -> Mọi tracker & Stress-test sau do chay lai cuc nhanh va dam bao cong bang 100% cung detector!
"""
import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tracker_proposed import AdaptiveGMCBufferedByteTracker


def cache_detections_for_sequence(model, seq_dir: Path, cache_file: Path, imgsz: int, conf: float, device: str):
    """Chay detector 1 lan cho chuoi anh va luu thanh file .npz theo tung frame_id."""
    if cache_file.exists():
        return
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    img_files = sorted(seq_dir.glob("*.jpg"))
    det_dict = {}
    for img_path in tqdm(img_files, desc=f"Detect {seq_dir.name}", leave=False):
        frame_key = img_path.stem
        results = model.predict(str(img_path), imgsz=imgsz, conf=conf, device=device, verbose=False)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            det_dict[frame_key] = np.empty((0, 6), dtype=np.float32)
        else:
            xyxy = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()[:, None]
            cls = boxes.cls.cpu().numpy()[:, None]
            det_dict[frame_key] = np.hstack([xyxy, scores, cls]).astype(np.float32)
    np.savez_compressed(cache_file, **det_dict)


def build_tracker(method_name: str, biou_buffer: float, gmc_threshold: float, gmc_downscale: float):
    if method_name == "bytetrack":
        return AdaptiveGMCBufferedByteTracker(gmc_method="none", biou_buffer=0.0)
    if method_name == "gmc_sparse":
        return AdaptiveGMCBufferedByteTracker(gmc_method="sparse_optflow", gmc_downscale=1.0, biou_buffer=0.0)
    if method_name == "gmc_orb":
        return AdaptiveGMCBufferedByteTracker(gmc_method="orb", gmc_downscale=1.0, biou_buffer=0.0)
    if method_name == "proposed_adaptive_gmc":
        return AdaptiveGMCBufferedByteTracker(
            gmc_method="adaptive_downscaled",
            gmc_downscale=gmc_downscale,
            gmc_threshold=gmc_threshold,
            biou_buffer=0.0,
        )
    if method_name == "proposed_full_biou":
        return AdaptiveGMCBufferedByteTracker(
            gmc_method="adaptive_downscaled",
            gmc_downscale=gmc_downscale,
            gmc_threshold=gmc_threshold,
            biou_buffer=biou_buffer,
        )
    # Tuy chon goi them boxmot neu da cai (ocsort, botsort_noreid, botsort_reid)
    if method_name in {"ocsort", "botsort_noreid", "botsort_reid"}:
        try:
            from boxmot import BotSort, OcSort
        except ImportError as e:
            raise ImportError(f"Can cai `pip install boxmot` de chay {method_name}") from e
        if method_name == "ocsort":
            return OcSort()
        if method_name == "botsort_noreid":
            return BotSort(reid_weights=None, device="cpu", half=False, with_reid=False, cmc_method="sparseOptFlow")
        return BotSort(reid_weights=Path("osnet_x0_25_msmt17.pt"), device="0", half=False, with_reid=True, cmc_method="sparseOptFlow")

    raise ValueError(f"Khong ho tro phuong phap: {method_name}")


def run_method_on_sequence(
    method_name: str,
    seq_dir: Path,
    cache_file: Path,
    out_method_dir: Path,
    fps_stride: int,
    biou_buffer: float,
    gmc_threshold: float,
    gmc_downscale: float,
) -> Dict:
    out_method_dir.mkdir(parents=True, exist_ok=True)
    img_files = sorted(seq_dir.glob("*.jpg"))
    det_cache = np.load(cache_file)

    tracker = build_tracker(method_name, biou_buffer, gmc_threshold, gmc_downscale)
    is_custom = isinstance(tracker, AdaptiveGMCBufferedByteTracker)

    track_lines: List[str] = []
    motion_rows: List[tuple] = []

    t0 = time.perf_counter()
    processed_frames = 0

    for idx, img_path in enumerate(img_files):
        if idx % fps_stride != 0:
            continue
        frame_id = int(img_path.stem)
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        dets = det_cache[img_path.stem] if img_path.stem in det_cache else np.empty((0, 6), dtype=np.float32)

        if is_custom:
            outputs, ego_mag = tracker.update(dets, frame)
        else:
            # Giao dien boxmot: update(dets[x1,y1,x2,y2,conf,cls], img) -> [x1,y1,x2,y2,id,conf,cls,ind]
            res = tracker.update(dets, frame)
            outputs = res[:, :7] if (res is not None and len(res) > 0) else np.empty((0, 7), dtype=np.float32)
            ego_mag = 0.0

        motion_rows.append((frame_id, round(float(ego_mag), 4)))
        for row in outputs:
            x1, y1, x2, y2, tid, score, cls_id = row
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            # Dinh dang MOTChallenge: frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, -1, -1
            track_lines.append(f"{frame_id},{int(tid)},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{score:.4f},{int(cls_id) + 1},-1,-1\n")
        processed_frames += 1

    elapsed = max(1e-6, time.perf_counter() - t0)
    fps = processed_frames / elapsed

    with open(out_method_dir / f"{seq_dir.name}.txt", "w", encoding="utf-8") as f:
        f.writelines(track_lines)

    with open(out_method_dir / f"motion_{seq_dir.name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_id", "ego_motion_px"])
        w.writerows(motion_rows)

    skip_rate = (tracker.gmc.skipped_frames / max(1, tracker.gmc.total_frames)) if is_custom else 0.0
    return {
        "method": method_name,
        "sequence": seq_dir.name,
        "fps_stride": fps_stride,
        "frames": processed_frames,
        "elapsed_s": round(elapsed, 3),
        "tracker_fps": round(fps, 2),
        "gmc_skip_ratio": round(skip_rate, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Chay benchmark MOT, Ablation Study, Stress-test va UAVDT")
    parser.add_argument("--weights", type=str, default="", help="Duong dan best.pt (bo trong neu da co cache)")
    parser.add_argument("--seq-dir", type=str, required=True, help="Thu muc chua cac chuoi anh (sequences/)")
    parser.add_argument("--cache-dir", type=str, required=True, help="Thu muc cache detection .npz")
    parser.add_argument("--out-dir", type=str, required=True, help="Thu muc luu file ket qua tracking")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["bytetrack", "gmc_sparse", "gmc_orb", "proposed_adaptive_gmc", "proposed_full_biou"],
    )
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.10, help="De nguong thap (0.10) de vong 2 BYTE tan dung box diem thap")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--fps-stride", type=int, default=1, help="1=30FPS goc, 2=15FPS stress-test, 3=10FPS stress-test")
    parser.add_argument("--biou-buffer", type=float, default=0.25)
    parser.add_argument("--gmc-threshold", type=float, default=1.5)
    parser.add_argument("--gmc-downscale", type=float, default=0.5)
    parser.add_argument("--max-seqs", type=int, default=0, help="Gioi han so chuoi de test nhanh (0 = tat ca)")
    args = parser.parse_args()

    seq_root = Path(args.seq_dir)
    cache_root = Path(args.cache_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    seqs = sorted([p for p in seq_root.iterdir() if p.is_dir()])
    if args.max_seqs > 0:
        seqs = seqs[: args.max_seqs]

    # Buoc 1: Cache detection neu chua co
    need_detect = [s for s in seqs if not (cache_root / f"{s.name}.npz").exists()]
    if need_detect:
        if not args.weights:
            raise ValueError("Chua co cache detection va khong truyen --weights best.pt!")
        from ultralytics import YOLO
        model = YOLO(args.weights)
        print(f"[1/2] Dang chay detector cache cho {len(need_detect)} chuoi...")
        for s in need_detect:
            cache_detections_for_sequence(model, s, cache_root / f"{s.name}.npz", args.imgsz, args.conf, args.device)

    # Buoc 2: Chay tung phuong phap tracking
    print(f"[2/2] Dang chay {len(args.methods)} tracker tren {len(seqs)} chuoi (fps_stride={args.fps_stride})...")
    speed_logs = []
    for method in args.methods:
        out_m = out_root / method
        for s in tqdm(seqs, desc=f"Track {method}"):
            stat = run_method_on_sequence(
                method_name=method,
                seq_dir=s,
                cache_file=cache_root / f"{s.name}.npz",
                out_method_dir=out_m,
                fps_stride=args.fps_stride,
                biou_buffer=args.biou_buffer,
                gmc_threshold=args.gmc_threshold,
                gmc_downscale=args.gmc_downscale,
            )
            speed_logs.append(stat)

    # Luu bang toc do (FPS & ty le bo qua GMC)
    log_path = out_root / "speed_stats.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(speed_logs[0].keys()))
        w.writeheader()
        w.writerows(speed_logs)
    print(f"[HOAN TAT] Ket qua tracking & toc do da luu tai: {out_root}")


if __name__ == "__main__":
    main()
