# -*- coding: utf-8 -*-
"""
Giai doan 3 & 4 (Evaluation): Cham diem MOTA, IDF1, IDSW, FP, FN, Precision, Recall, FPS bang `motmetrics`.
Tu dong tach bao cao theo:
  - Toan bo tap (Overall)
  - Nhom Camera on dinh (static_slow)
  - Nhom Camera chuyen dong manh (fast_moving)
Xuat san file CSV va bang LaTeX (.tex) de dan thang vao Overleaf!
"""
import argparse
from pathlib import Path
from typing import Dict, List

import motmetrics as mm
import numpy as np
import pandas as pd


def load_mot_txt(path: Path, fps_stride: int = 1) -> Dict[int, np.ndarray]:
    """Doc file MOT format: frame, id, x, y, w, h, conf, ..."""
    frames: Dict[int, list] = {}
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            fid = int(float(parts[0]))
            if fps_stride > 1 and (fid - 1) % fps_stride != 0:
                continue
            tid = int(float(parts[1]))
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            frames.setdefault(fid, []).append([tid, x, y, w, h])
    return {k: np.asarray(v, dtype=np.float32) for k, v in frames.items()}


def eval_sequence(gt_file: Path, pred_file: Path, fps_stride: int = 1, iou_thresh: float = 0.5):
    gt = load_mot_txt(gt_file, fps_stride=fps_stride)
    pred = load_mot_txt(pred_file, fps_stride=fps_stride)
    acc = mm.MOTAccumulator(auto_id=True)

    all_frames = sorted(set(gt.keys()) | set(pred.keys()))
    for fid in all_frames:
        gt_objs = gt.get(fid, np.empty((0, 5), dtype=np.float32))
        pr_objs = pred.get(fid, np.empty((0, 5), dtype=np.float32))

        gt_ids = gt_objs[:, 0].astype(int).tolist() if len(gt_objs) else []
        pr_ids = pr_objs[:, 0].astype(int).tolist() if len(pr_objs) else []

        if len(gt_objs) and len(pr_objs):
            dist = mm.distances.iou_matrix(gt_objs[:, 1:5], pr_objs[:, 1:5], max_iou=1.0 - iou_thresh)
        else:
            dist = np.empty((len(gt_ids), len(pr_ids)), dtype=np.float32)
        acc.update(gt_ids, pr_ids, dist)
    return acc


def evaluate_method(gt_root: Path, pred_dir: Path, seq_names: List[str], fps_stride: int) -> pd.DataFrame:
    mh = mm.metrics.create()
    accs, names = [], []
    for seq in seq_names:
        gt_file = gt_root / seq / "gt" / "gt.txt"
        pred_file = pred_dir / f"{seq}.txt"
        if not gt_file.exists() or not pred_file.exists():
            continue
        accs.append(eval_sequence(gt_file, pred_file, fps_stride=fps_stride))
        names.append(seq)

    if not accs:
        return pd.DataFrame()

    metrics = ["mota", "idf1", "num_switches", "num_false_positives", "num_misses", "precision", "recall"]
    summary = mh.compute_many(accs, metrics=metrics, names=names, generate_overall=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Cham diem MOT va xuat bang CSV + LaTeX cho Overleaf")
    parser.add_argument("--gt-dir", type=str, required=True, help="Thu muc MOT GT (vd: data/processed/mot_gt/test-dev)")
    parser.add_argument("--pred-root", type=str, required=True, help="Thu muc chua ket qua cac tracker")
    parser.add_argument("--motion-csv", type=str, default="", help="File camera_motion_split.csv tu buoc EDA")
    parser.add_argument("--out-dir", type=str, default="outputs/eval")
    parser.add_argument("--fps-stride", type=int, default=1, help="Khop voi fps_stride khi chay benchmark (1/2/3)")
    args = parser.parse_args()

    gt_root = Path(args.gt_dir)
    pred_root = Path(args.pred_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_seqs = sorted([p.name for p in gt_root.iterdir() if p.is_dir() and (p / "gt" / "gt.txt").exists()])
    motion_groups = {"Overall": all_seqs}
    if args.motion_csv and Path(args.motion_csv).exists():
        mdf = pd.read_csv(args.motion_csv)
        fast = [s for s in mdf[mdf["motion_group"] == "fast_moving"]["sequence"].tolist() if s in all_seqs]
        slow = [s for s in mdf[mdf["motion_group"] == "static_slow"]["sequence"].tolist() if s in all_seqs]
        if slow:
            motion_groups["Static/Slow Camera"] = slow
        if fast:
            motion_groups["Fast Moving Camera"] = fast

    # Doc toc do FPS neu co
    fps_map = {}
    speed_csv = pred_root / "speed_stats.csv"
    if speed_csv.exists():
        sdf = pd.read_csv(speed_csv)
        fps_map = sdf.groupby("method")["tracker_fps"].mean().to_dict()

    methods = sorted([p.name for p in pred_root.iterdir() if p.is_dir()])
    rows = []

    for m in methods:
        for group_name, seq_list in motion_groups.items():
            summary = evaluate_method(gt_root, pred_root / m, seq_list, fps_stride=args.fps_stride)
            if summary.empty or "OVERALL" not in summary.index:
                continue
            ov = summary.loc["OVERALL"]
            rows.append({
                "Method": m,
                "Subset": group_name,
                "MOTA (%)": round(float(ov["mota"]) * 100.0, 2),
                "IDF1 (%)": round(float(ov["idf1"]) * 100.0, 2),
                "IDSW": int(ov["num_switches"]),
                "FP": int(ov["num_false_positives"]),
                "FN": int(ov["num_misses"]),
                "Precision (%)": round(float(ov["precision"]) * 100.0, 2),
                "Recall (%)": round(float(ov["recall"]) * 100.0, 2),
                "Tracker FPS": round(float(fps_map.get(m, 0.0)), 1),
            })

    res_df = pd.DataFrame(rows)
    if res_df.empty:
        print("[CANH BAO] Khong co ket qua nao de cham. Kiem tra lai --gt-dir va --pred-root.")
        return

    csv_out = out_dir / "summary_metrics.csv"
    res_df.to_csv(csv_out, index=False)

    # Xuat bang LaTeX san sang dan vao Overleaf
    tex_out = out_dir / "summary_table.tex"
    latex_str = res_df.to_latex(index=False, float_format="%.2f", caption="Ket qua danh gia MOT (CV-27)", label="tab:cv27_mot")
    with open(tex_out, "w", encoding="utf-8") as f:
        f.write(latex_str)

    print("\n=== BANG TONG HOP KET QUA MOT ===")
    print(res_df.to_string(index=False))
    print(f"\nDa luu CSV: {csv_out}")
    print(f"Da luu LaTeX: {tex_out}")


if __name__ == "__main__":
    main()
