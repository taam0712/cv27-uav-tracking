# -*- coding: utf-8 -*-
"""
Giai doan 5 (Mức 2): Xuat Video Demo so sanh song song (Side-by-Side):
  - Ben trai : Baseline (ByteTrack - Khong bu chuyen dong camera)
  - Ben phai : Mo hinh de xuat (Adaptive/Downscaled GMC + Buffered IoU)
Co ve:
  - Khung gioi han + Track ID mau theo ID
  - Duoi quy dao (trajectory trails) 20 frame gan nhat
  - Thanh do cuong do dich chuyen camera (Ego-Motion Magnitude) + Tong so ID duy nhat (phan anh nhay ID)
  - Tu dong chup chuoi anh (t, t+5, t+10, t+15) tai thoi diem camera xoay manh nhat de dua vao Overleaf/Poster!
"""
import argparse
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


def id_to_color(track_id: int) -> tuple:
    rng = np.random.default_rng(track_id * 2654435761 % (2**32))
    c = rng.integers(60, 245, size=3)
    return int(c[0]), int(c[1]), int(c[2])


def load_tracks(track_file: Path) -> Dict[int, List[tuple]]:
    by_frame = defaultdict(list)
    with open(track_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            fid = int(float(parts[0]))
            tid = int(float(parts[1]))
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            by_frame[fid].append((tid, x, y, w, h))
    return by_frame


def draw_panel(
    frame: np.ndarray,
    objs: List[tuple],
    trails: Dict[int, deque],
    seen_ids: set,
    title: str,
    ego_mag: float,
    banner_color: tuple,
) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]

    for tid, x, y, bw, bh in objs:
        seen_ids.add(tid)
        color = id_to_color(tid)
        x1, y1 = int(x), int(y)
        x2, y2 = int(x + bw), int(y + bh)
        cx, cy = int(x + bw * 0.5), int(y + bh * 0.5)
        trails[tid].append((cx, cy))

        # Ve duoi quy dao
        pts = list(trails[tid])
        for i in range(1, len(pts)):
            cv2.line(vis, pts[i - 1], pts[i], color, 2, cv2.LINE_AA)

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"ID:{tid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(vis, label, (x1 + 2, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # HUD phia tren
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, 54), banner_color, -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0, vis)

    cv2.putText(vis, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    stats = f"Active: {len(objs)}  |  Unique IDs: {len(seen_ids)}  |  Camera Motion: {ego_mag:.1f} px/f"
    cv2.putText(vis, stats, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 245, 255), 1, cv2.LINE_AA)

    # Thanh do cuong do chuyen dong camera (ego-motion bar)
    bar_w = 140
    bar_x = w - bar_w - 14
    bar_y = 20
    cv2.rectangle(vis, (bar_x, bar_y), (bar_x + bar_w, bar_y + 16), (220, 220, 220), 1)
    fill_w = int(min(1.0, ego_mag / 20.0) * (bar_w - 2))
    bar_col = (60, 200, 80) if ego_mag < 3.0 else ((0, 180, 255) if ego_mag < 8.0 else (40, 40, 235))
    if fill_w > 0:
        cv2.rectangle(vis, (bar_x + 1, bar_y + 1), (bar_x + 1 + fill_w, bar_y + 15), bar_col, -1)
    return vis


def main():
    parser = argparse.ArgumentParser(description="Xuat Video Demo Side-by-Side (No CMC vs Proposed CMC+BIoU)")
    parser.add_argument("--seq-dir", type=str, required=True, help="Thu muc chua chuoi khung hinh .jpg")
    parser.add_argument("--left-track", type=str, required=True, help="File tracking ben trai (Baseline)")
    parser.add_argument("--right-track", type=str, required=True, help="File tracking ben phai (Proposed)")
    parser.add_argument("--motion-log", type=str, default="", help="File motion_<seq>.csv de hien thi cuong do camera")
    parser.add_argument("--left-title", type=str, default="Baseline: ByteTrack (Khong CMC)")
    parser.add_argument("--right-title", type=str, default="Proposed: Adaptive GMC + BIoU")
    parser.add_argument("--out-video", type=str, required=True)
    parser.add_argument("--snapshot-dir", type=str, default="", help="Tu dong chup 4 anh (t, t+5, t+10, t+15) luc camera quay manh")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--resize-width", type=int, default=640, help="Chieu rong moi panel (tong video = 2x)")
    args = parser.parse_args()

    seq_dir = Path(args.seq_dir)
    img_files = sorted(seq_dir.glob("*.jpg"))
    if not img_files:
        raise FileNotFoundError(f"Khong tim thay anh .jpg trong {seq_dir}")

    left_tracks = load_tracks(Path(args.left_track))
    right_tracks = load_tracks(Path(args.right_track))

    motion_map = {}
    peak_frame_id = None
    if args.motion_log and Path(args.motion_log).exists():
        mdf = pd.read_csv(args.motion_log)
        motion_map = dict(zip(mdf["frame_id"].astype(int), mdf["ego_motion_px"].astype(float)))
        if len(mdf) > 20:
            peak_frame_id = int(mdf.iloc[5:-15].sort_values("ego_motion_px", ascending=False).iloc[0]["frame_id"])

    sample = cv2.imread(str(img_files[0]))
    orig_h, orig_w = sample.shape[:2]
    scale = args.resize_width / float(orig_w)
    panel_w = args.resize_width
    panel_h = int(round(orig_h * scale))

    out_video = Path(args.out_video)
    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (panel_w * 2, panel_h))

    snap_dir = Path(args.snapshot_dir) if args.snapshot_dir else None
    if snap_dir:
        snap_dir.mkdir(parents=True, exist_ok=True)
    snap_targets = {peak_frame_id + k for k in (0, 5, 10, 15)} if peak_frame_id is not None else set()

    trails_l = defaultdict(lambda: deque(maxlen=20))
    trails_r = defaultdict(lambda: deque(maxlen=20))
    seen_l, seen_r = set(), set()

    for img_path in tqdm(img_files, desc="Render side-by-side"):
        fid = int(img_path.stem)
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        frame_rs = cv2.resize(frame, (panel_w, panel_h))

        objs_l = [(tid, x * scale, y * scale, bw * scale, bh * scale) for tid, x, y, bw, bh in left_tracks.get(fid, [])]
        objs_r = [(tid, x * scale, y * scale, bw * scale, bh * scale) for tid, x, y, bw, bh in right_tracks.get(fid, [])]
        ego = motion_map.get(fid, 0.0)

        pan_l = draw_panel(frame_rs, objs_l, trails_l, seen_l, args.left_title, ego, banner_color=(30, 30, 120))
        pan_r = draw_panel(frame_rs, objs_r, trails_r, seen_r, args.right_title, ego, banner_color=(30, 95, 45))
        combined = np.hstack([pan_l, pan_r])
        writer.write(combined)

        if snap_dir and fid in snap_targets:
            cv2.imwrite(str(snap_dir / f"compare_frame_{fid:06d}.png"), combined)

    writer.release()
    print(f"[XONG] Da xuat video so sanh: {out_video}")
    if snap_dir and snap_targets:
        print(f"[XONG] Da chup 4 anh khung hinh tai dinh chuyen dong camera (frame {peak_frame_id}): {snap_dir}")


if __name__ == "__main__":
    main()
