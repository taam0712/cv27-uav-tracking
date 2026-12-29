# -*- coding: utf-8 -*-
"""
Giai doan 1 (EDA):
  1) Thong ke phan bo lop, kich thuoc vat the (Small <32x32, Medium 32-96, Large >96), muc do che khuat
  2) Uoc luong cuong do chuyen dong camera (ego-motion magnitude) tren tung chuoi test-dev
     de tach thanh 2 nhom: Camera on dinh (static_slow) vs Camera chuyen dong manh (fast_moving)
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gmc import GlobalMotionCompensator

CLASS_NAMES = {
    1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van",
    6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor",
}
MOT5_IDS = {1, 4, 5, 6, 9}


def analyze_annotations(vis_root: Path, out_dir: Path):
    cls_counter = Counter()
    size_counter = Counter()
    occl_counter = Counter()
    areas = []

    for split_folder in ["VisDrone2019-MOT-train", "VisDrone2019-MOT-val", "VisDrone2019-MOT-test-dev"]:
        ann_dir = vis_root / split_folder / "annotations"
        if not ann_dir.exists():
            continue
        for ann_file in sorted(ann_dir.glob("*.txt")):
            with open(ann_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) < 10:
                        continue
                    w, h = float(parts[4]), float(parts[5])
                    score = int(float(parts[6]))
                    cat = int(parts[7])
                    occl = int(parts[9])
                    if score == 0 or cat not in MOT5_IDS or w <= 1 or h <= 1:
                        continue
                    cls_counter[CLASS_NAMES[cat]] += 1
                    area = w * h
                    areas.append(np.sqrt(area))
                    if area < 32 * 32:
                        size_counter["Nho (<32x32 px)"] += 1
                    elif area < 96 * 96:
                        size_counter["Vua (32-96 px)"] += 1
                    else:
                        size_counter["Lon (>96x96 px)"] += 1
                    occl_label = {0: "Khong khuat (0)", 1: "Khuat nhe (1)", 2: "Khuat nang (2)"}.get(occl, "Khac")
                    occl_counter[occl_label] += 1

    if not areas:
        print("[CANH BAO] Khong doc duoc annotation nao. Kiem tra lai --visdrone-root.")
        return

    # 1. Bieu do phan bo lop & kich thuoc vat the
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=180)

    # Subplot 1: Class distribution
    cls_items = sorted(cls_counter.items(), key=lambda x: -x[1])
    axes[0].bar([k for k, _ in cls_items], [v for _, v in cls_items], color="#1e3a5f")
    axes[0].set_title("Phan bo 5 lop MOT chuan (VisDrone-MOT)")
    axes[0].set_ylabel("So luong bounding box")
    axes[0].tick_params(axis="x", rotation=20)

    # Subplot 2: Size distribution
    total = sum(size_counter.values())
    sz_labels = ["Nho (<32x32 px)", "Vua (32-96 px)", "Lon (>96x96 px)"]
    sz_vals = [100.0 * size_counter[k] / total for k in sz_labels]
    bars = axes[1].bar(sz_labels, sz_vals, color=["#dc2626", "#2563eb", "#16a34a"])
    axes[1].set_title("Ty le kich thuoc vat the (%)")
    axes[1].set_ylabel("Ty le (%)")
    axes[1].set_ylim(0, max(sz_vals) + 12)
    for b, v in zip(bars, sz_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)

    # Subplot 3: Occlusion distribution
    oc_labels = ["Khong khuat (0)", "Khuat nhe (1)", "Khuat nang (2)"]
    oc_vals = [100.0 * occl_counter[k] / total for k in oc_labels]
    bars2 = axes[2].bar(oc_labels, oc_vals, color=["#0f766e", "#d97706", "#7c2d12"])
    axes[2].set_title("Ty le muc do che khuat (%)")
    axes[2].set_ylabel("Ty le (%)")
    axes[2].set_ylim(0, max(oc_vals) + 12)
    for b, v in zip(bars2, oc_vals):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9)

    plt.tight_layout()
    fig_path = out_dir / "eda_visdrone_overview.png"
    plt.savefig(fig_path)
    plt.close()
    print(f"[EDA] Da luu bieu do tong quan: {fig_path}")


def classify_camera_motion(seq_root: Path, out_dir: Path, sample_step: int = 2):
    if not seq_root.exists():
        print(f"[BO QUA] Khong tim thay {seq_root}")
        return

    rows = []
    seqs = sorted([p for p in seq_root.iterdir() if p.is_dir()])
    for seq_dir in tqdm(seqs, desc="Do chuyen dong camera"):
        imgs = sorted(seq_dir.glob("*.jpg"))
        if len(imgs) < 2:
            continue
        gmc = GlobalMotionCompensator(method="sparse_optflow", downscale=0.5)
        mags = []
        for idx in range(0, len(imgs), sample_step):
            frame = cv2.imread(str(imgs[idx]))
            if frame is None:
                continue
            _, mag = gmc.apply(frame)
            if idx > 0:
                mags.append(mag / sample_step)  # quy ve px/frame
        mean_mag = float(np.mean(mags)) if mags else 0.0
        p90_mag = float(np.percentile(mags, 90)) if mags else 0.0
        max_mag = float(np.max(mags)) if mags else 0.0
        rows.append({
            "sequence": seq_dir.name,
            "num_frames": len(imgs),
            "mean_ego_px": round(mean_mag, 3),
            "p90_ego_px": round(p90_mag, 3),
            "max_ego_px": round(max_mag, 3),
        })

    df = pd.DataFrame(rows).sort_values("mean_ego_px", ascending=False).reset_index(drop=True)
    median_mag = df["mean_ego_px"].median() if len(df) else 2.0
    threshold = max(median_mag, 2.0)
    df["motion_group"] = np.where(df["mean_ego_px"] >= threshold, "fast_moving", "static_slow")

    csv_path = out_dir / "camera_motion_split.csv"
    df.to_csv(csv_path, index=False)
    print(f"[EDA] Da luu phan nhom chuyen dong camera (nguong={threshold:.2f} px/frame): {csv_path}")

    # Ve bieu do xep hang chuyen dong camera
    if len(df):
        fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(df))), dpi=180)
        colors = ["#dc2626" if g == "fast_moving" else "#2563eb" for g in df["motion_group"]]
        ax.barh(df["sequence"][::-1], df["mean_ego_px"][::-1], color=colors[::-1])
        ax.axvline(threshold, color="#111827", linestyle="--", linewidth=1.2, label=f"Nguong tach ({threshold:.2f} px/frame)")
        ax.set_xlabel("Cuong do dich chuyen nen trung binh (px/frame)")
        ax.set_title("Xep hang muc do chuyen dong camera UAV tren VisDrone2019-MOT-test-dev")
        ax.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "camera_motion_ranking.png")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="EDA du lieu VisDrone2019-MOT va tach nhom camera dong/tinh")
    parser.add_argument("--visdrone-root", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default="outputs/eda")
    parser.add_argument("--split-for-motion", type=str, default="VisDrone2019-MOT-test-dev")
    args = parser.parse_args()

    vis_root = Path(args.visdrone_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    analyze_annotations(vis_root, out_dir)
    classify_camera_motion(vis_root / args.split_for_motion / "sequences", out_dir)


if __name__ == "__main__":
    main()
