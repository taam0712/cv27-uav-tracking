# -*- coding: utf-8 -*-
"""
Giai doan 1: Chuyen doi VisDrone2019-MOT sang:
  1) Dinh dang YOLO (images/ + labels/) de huan luyen YOLOv8/YOLOv11
  2) Dinh dang MOTChallenge Ground Truth (gt/<split>/<seq>/gt/gt.txt) de cham TrackEval / motmetrics

Mac dinh loc 5 lop MOT chuan VisDrone (pedestrian, car, van, truck, bus) giong UAVMOT/DroneMOT/MM-Tracker.
Co the bat --all-10-classes neu muon giu du 10 lop.
"""
import argparse
import os
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
from tqdm import tqdm

# Anh xa lop VisDrone goc -> 5 lop MOT chuan (0-indexed cho YOLO)
VISDRONE_TO_5CLS = {
    1: 0,  # pedestrian
    4: 1,  # car
    5: 2,  # van
    6: 3,  # truck
    9: 4,  # bus
}

# Anh xa du 10 lop VisDrone (1..10 -> 0..9)
VISDRONE_TO_10CLS = {i: i - 1 for i in range(1, 11)}


def parse_visdrone_ann(ann_path: Path, class_map: dict):
    """Doc file annotation .txt cua VisDrone-MOT, nhom theo frame_index."""
    by_frame = defaultdict(list)
    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 8:
                continue
            frame_id = int(parts[0])
            target_id = int(parts[1])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            score = int(float(parts[6]))
            cat = int(parts[7])
            trunc = int(parts[8]) if len(parts) > 8 else 0
            occl = int(parts[9]) if len(parts) > 9 else 0

            # Bo ignored regions (score == 0 hoac cat == 0 hoac cat == 11) va box loi
            if score == 0 or cat not in class_map or w <= 1 or h <= 1:
                continue
            by_frame[frame_id].append((target_id, x, y, w, h, class_map[cat], trunc, occl))
    return by_frame


def prepare_split(
    split_dir: Path,
    split_name: str,
    out_yolo: Path,
    out_mot: Path,
    class_map: dict,
    frame_stride: int = 1,
    copy_images: bool = False,
):
    seq_root = split_dir / "sequences"
    ann_root = split_dir / "annotations"
    if not seq_root.exists():
        print(f"[BO QUA] Khong tim thay {seq_root}")
        return

    yolo_img_dir = out_yolo / "images" / split_name
    yolo_lbl_dir = out_yolo / "labels" / split_name
    yolo_img_dir.mkdir(parents=True, exist_ok=True)
    yolo_lbl_dir.mkdir(parents=True, exist_ok=True)

    seqs = sorted([p for p in seq_root.iterdir() if p.is_dir()])
    print(f"[{split_name}] Dang xu ly {len(seqs)} chuoi video (stride={frame_stride})...")

    total_frames = 0
    total_boxes = 0

    for seq_dir in tqdm(seqs, desc=f"Prepare {split_name}"):
        seq_name = seq_dir.name
        ann_file = ann_root / f"{seq_name}.txt"
        if not ann_file.exists():
            continue

        by_frame = parse_visdrone_ann(ann_file, class_map)
        img_files = sorted(seq_dir.glob("*.jpg"))
        if not img_files:
            continue

        # Doc kich thuoc khung hinh 1 lan cho ca chuoi
        sample_img = cv2.imread(str(img_files[0]))
        if sample_img is None:
            continue
        img_h, img_w = sample_img.shape[:2]

        # 1) Ghi file MOTChallenge GT (giu nguyen moi frame)
        gt_seq_dir = out_mot / split_name / seq_name / "gt"
        gt_seq_dir.mkdir(parents=True, exist_ok=True)
        gt_lines = []
        for frame_id in sorted(by_frame.keys()):
            for tid, x, y, w, h, cls_id, trunc, occl in by_frame[frame_id]:
                # MOTChallenge format: frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, vis
                vis = 1.0 if occl == 0 else (0.5 if occl == 1 else 0.2)
                gt_lines.append(f"{frame_id},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,{cls_id + 1},{vis:.2f}\n")
        with open(gt_seq_dir / "gt.txt", "w", encoding="utf-8") as f:
            f.writelines(gt_lines)

        # Ghi seqinfo.ini chuan MOTChallenge
        seqinfo = (
            "[Sequence]\n"
            f"name={seq_name}\n"
            "imDir=img1\n"
            "frameRate=30\n"
            f"seqLength={len(img_files)}\n"
            f"imWidth={img_w}\n"
            f"imHeight={img_h}\n"
            "imExt=.jpg\n"
        )
        with open(out_mot / split_name / seq_name / "seqinfo.ini", "w", encoding="utf-8") as f:
            f.write(seqinfo)

        # 2) Xuat tap YOLO (co the lay buoc nhay frame_stride cho train de giam trung lap frame)
        for idx, img_path in enumerate(img_files):
            if idx % frame_stride != 0:
                continue
            frame_id = int(img_path.stem)
            objs = by_frame.get(frame_id, [])

            out_stem = f"{seq_name}_{img_path.stem}"
            dst_img = yolo_img_dir / f"{out_stem}.jpg"
            dst_lbl = yolo_lbl_dir / f"{out_stem}.txt"

            if not dst_img.exists():
                if copy_images:
                    shutil.copy2(img_path, dst_img)
                else:
                    try:
                        os.symlink(img_path.resolve(), dst_img)
                    except OSError:
                        shutil.copy2(img_path, dst_img)

            yolo_lines = []
            for _, x, y, w, h, cls_id, _, _ in objs:
                xc = max(0.0, min(1.0, (x + w / 2.0) / img_w))
                yc = max(0.0, min(1.0, (y + h / 2.0) / img_h))
                wn = max(0.0, min(1.0, w / img_w))
                hn = max(0.0, min(1.0, h / img_h))
                if wn > 0 and hn > 0:
                    yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")
                    total_boxes += 1

            with open(dst_lbl, "w", encoding="utf-8") as f:
                f.writelines(yolo_lines)
            total_frames += 1

    print(f"[{split_name}] Hoan tat: {total_frames} anh YOLO, {total_boxes} bounding boxes.")


def main():
    parser = argparse.ArgumentParser(description="Chuan bi VisDrone2019-MOT cho YOLO va MOT evaluation")
    parser.add_argument("--visdrone-root", type=str, required=True, help="Thu muc goc chua VisDrone2019-MOT-{train,val,test-dev}")
    parser.add_argument("--out-root", type=str, default="data/processed", help="Thu muc dau ra")
    parser.add_argument("--train-stride", type=int, default=2, help="Buoc nhay frame cho tap train (mac dinh 2 de train nhanh & do overfit)")
    parser.add_argument("--all-10-classes", action="store_true", help="Giu du 10 lop thay vi 5 lop MOT chuan")
    parser.add_argument("--copy-images", action="store_true", help="Copy anh thay vi tao symlink")
    args = parser.parse_args()

    vis_root = Path(args.visdrone_root)
    out_root = Path(args.out_root)
    class_map = VISDRONE_TO_10CLS if args.all_10_classes else VISDRONE_TO_5CLS
    tag = "yolo_10cls" if args.all_10_classes else "yolo_5cls"

    out_yolo = out_root / tag
    out_mot = out_root / "mot_gt"

    splits = [
        ("VisDrone2019-MOT-train", "train", args.train_stride),
        ("VisDrone2019-MOT-val", "val", 1),
        ("VisDrone2019-MOT-test-dev", "test-dev", 1),
    ]
    for folder_name, split_name, stride in splits:
        prepare_split(
            vis_root / folder_name,
            split_name=split_name,
            out_yolo=out_yolo,
            out_mot=out_mot,
            class_map=class_map,
            frame_stride=stride,
            copy_images=args.copy_images,
        )


if __name__ == "__main__":
    main()
