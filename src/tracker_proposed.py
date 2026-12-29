# -*- coding: utf-8 -*-
"""
Bo theo doi da doi tuong (MOT) cho video UAV khi camera chuyen dong (CV-27):
  - Mo hinh trang thai Kalman Filter [cx, cy, w, h, vx, vy, vw, vh]
  - Tich hop Bu chuyen dong camera (GMC Warp) chieu truc tiep trang thai Kalman tu (t-1) -> (t)
  - Ghep noi 2 vong BYTE (high-score -> low-score) de khoi phuc vat the nho / mo do rung lac
  - Cai tien DE XUAT: Buffered IoU (BIoU) noi rong nhe vung khop cho vat the nho UAV
    nham tranh tinh trang IoU = 0 khi vat the chi lech vai pixel luc UAV xoay nhanh.
"""
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.gmc import GlobalMotionCompensator


def xyxy_to_xywh(box: np.ndarray) -> np.ndarray:
    w = max(1.0, box[2] - box[0])
    h = max(1.0, box[3] - box[1])
    return np.array([box[0] + w * 0.5, box[1] + h * 0.5, w, h], dtype=np.float32)


def xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    cx, cy, w, h = xywh[:4]
    w = max(1.0, w)
    h = max(1.0, h)
    return np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float32)


def expand_boxes_xyxy(boxes: np.ndarray, buffer_ratio: float, small_area_thresh: float = 1600.0) -> np.ndarray:
    """
    Buffered IoU (BIoU) thich nghi cho UAV:
      - Voi vat the nho (dien tich < small_area_thresh, vd < 40x40 px), ap dung he so noi rong day du (buffer_ratio)
      - Voi vat the lon hon, noi rong nhe hon (0.5 * buffer_ratio) de giu do chinh xac phan tach.
    """
    if buffer_ratio <= 0.0 or len(boxes) == 0:
        return boxes
    out = boxes.copy().astype(np.float32)
    w = np.maximum(1.0, out[:, 2] - out[:, 0])
    h = np.maximum(1.0, out[:, 3] - out[:, 1])
    areas = w * h
    ratios = np.where(areas < small_area_thresh, buffer_ratio, buffer_ratio * 0.5)
    dw = w * ratios
    dh = h * ratios
    out[:, 0] -= dw
    out[:, 1] -= dh
    out[:, 2] += dw
    out[:, 3] += dh
    return out


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray, buffer_ratio: float = 0.0) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = expand_boxes_xyxy(boxes_a, buffer_ratio)
    b = expand_boxes_xyxy(boxes_b, buffer_ratio)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(1e-6, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))
    area_b = np.maximum(1e-6, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
    union = area_a[:, None] + area_b[None, :] - inter
    return (inter / np.maximum(union, 1e-6)).astype(np.float32)


class KalmanBoxTrack:
    """Bo loc Kalman trang thai 8 chieu [cx, cy, w, h, vx, vy, vw, vh] ho tro GMC warp."""

    _id_counter = 0

    @classmethod
    def reset_id_counter(cls):
        cls._id_counter = 0

    def __init__(self, xyxy: np.ndarray, score: float, cls_id: int, frame_id: int):
        KalmanBoxTrack._id_counter += 1
        self.track_id = KalmanBoxTrack._id_counter
        self.score = float(score)
        self.cls_id = int(cls_id)
        self.frame_id = int(frame_id)
        self.hits = 1
        self.time_since_update = 0

        # Trang thai [cx, cy, w, h, vx, vy, vw, vh]
        xywh = xyxy_to_xywh(xyxy)
        self.x = np.zeros(8, dtype=np.float32)
        self.x[:4] = xywh

        self.F = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        self.H_obs = np.eye(4, 8, dtype=np.float32)
        std_pos = 0.05 * np.array([xywh[2], xywh[3], xywh[2], xywh[3]], dtype=np.float32)
        std_vel = 0.01 * np.array([xywh[2], xywh[3], xywh[2], xywh[3]], dtype=np.float32)
        self.P = np.diag(np.concatenate([2 * std_pos, 10 * std_vel]) ** 2).astype(np.float32)

    def predict(self):
        w = max(10.0, self.x[2])
        h = max(10.0, self.x[3])
        q_pos = 0.05 * np.array([w, h, w, h], dtype=np.float32)
        q_vel = 0.01 * np.array([w, h, w, h], dtype=np.float32)
        Q = np.diag(np.concatenate([q_pos, q_vel]) ** 2).astype(np.float32)

        self.x = self.F @ self.x
        self.x[2] = max(2.0, self.x[2])
        self.x[3] = max(2.0, self.x[3])
        self.P = self.F @ self.P @ self.F.T + Q
        self.time_since_update += 1

    def apply_gmc(self, H_affine: np.ndarray):
        """Chieu trang thai Kalman qua ma tran chuyen dong camera H (2x3) tu (t-1) -> (t)."""
        R = H_affine[:, :2]
        t = H_affine[:, 2]

        # Chieu tam (cx, cy)
        center = R @ self.x[:2] + t
        self.x[0], self.x[1] = center[0], center[1]

        # Cap nhat kich thuoc theo ti le thu phong cua ma tran R
        scale = float(np.sqrt(max(1e-6, abs(np.linalg.det(R)))))
        self.x[2] = max(2.0, self.x[2] * scale)
        self.x[3] = max(2.0, self.x[3] * scale)

        # Xoay vector van toc (vx, vy)
        vel = R @ self.x[4:6]
        self.x[4], self.x[5] = vel[0], vel[1]

    def update(self, xyxy: np.ndarray, score: float, cls_id: int, frame_id: int):
        z = xyxy_to_xywh(xyxy)
        w = max(10.0, self.x[2])
        h = max(10.0, self.x[3])
        r_std = 0.05 * np.array([w, h, w, h], dtype=np.float32)
        R_mat = np.diag(r_std ** 2).astype(np.float32)

        y = z - (self.H_obs @ self.x)
        S = self.H_obs @ self.P @ self.H_obs.T + R_mat
        K = self.P @ self.H_obs.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.x[2] = max(2.0, self.x[2])
        self.x[3] = max(2.0, self.x[3])
        I = np.eye(8, dtype=np.float32)
        self.P = (I - K @ self.H_obs) @ self.P

        self.score = float(score)
        self.cls_id = int(cls_id)
        self.frame_id = int(frame_id)
        self.hits += 1
        self.time_since_update = 0

    def to_xyxy(self) -> np.ndarray:
        return xywh_to_xyxy(self.x[:4])


class AdaptiveGMCBufferedByteTracker:
    """
    Bo theo doi thong nhat cho phep bat/tat tung thanh phan Ablation Study:
      - gmc_method = "none"                -> ByteTrack thuan (Baseline)
      - gmc_method = "sparse_optflow"      -> ByteTrack + SparseOptFlow GMC
      - gmc_method = "orb"                 -> ByteTrack + ORB GMC
      - gmc_method = "adaptive_downscaled" -> De xuat Adaptive/Downscaled GMC
      - biou_buffer > 0.0                  -> Bat them Buffered IoU (BIoU) cho vat the nho UAV
    """

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.10,
        new_track_thresh: float = 0.50,
        match_thresh_1: float = 0.25,
        match_thresh_2: float = 0.15,
        max_age: int = 30,
        min_hits: int = 2,
        gmc_method: str = "adaptive_downscaled",
        gmc_downscale: float = 0.5,
        gmc_threshold: float = 1.5,
        biou_buffer: float = 0.25,
    ):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh_1 = match_thresh_1
        self.match_thresh_2 = match_thresh_2
        self.max_age = max_age
        self.min_hits = min_hits
        self.biou_buffer = biou_buffer

        self.gmc = GlobalMotionCompensator(
            method=gmc_method,
            downscale=gmc_downscale,
            motion_threshold=gmc_threshold,
        )
        self.tracks: List[KalmanBoxTrack] = []
        self.frame_count = 0

    def reset(self):
        KalmanBoxTrack.reset_id_counter()
        self.tracks = []
        self.frame_count = 0
        self.gmc.reset()

    @staticmethod
    def _associate(
        tracks: List[KalmanBoxTrack],
        dets: np.ndarray,
        iou_thresh: float,
        biou_buffer: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if len(tracks) == 0 or len(dets) == 0:
            return [], list(range(len(tracks))), list(range(len(dets)))

        trk_boxes = np.stack([t.to_xyxy() for t in tracks], axis=0)
        iou_mat = compute_iou_matrix(trk_boxes, dets[:, :4], buffer_ratio=biou_buffer)
        cost_mat = 1.0 - iou_mat

        row_ind, col_ind = linear_sum_assignment(cost_mat)
        matches = []
        matched_t, matched_d = set(), set()
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= iou_thresh:
                matches.append((r, c))
                matched_t.add(r)
                matched_d.add(c)

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [j for j in range(len(dets)) if j not in matched_d]
        return matches, unmatched_t, unmatched_d

    def update(self, detections: np.ndarray, frame: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
        """
        detections: ndarray shape (N, 6) -> [x1, y1, x2, y2, score, cls_id]
        frame     : anh BGR hien tai de tinh GMC
        Tra ve:
          outputs : ndarray shape (M, 7) -> [x1, y1, x2, y2, track_id, score, cls_id]
          ego_mag : cuong do dich chuyen nen (px)
        """
        self.frame_count += 1
        if detections is None or len(detections) == 0:
            dets = np.empty((0, 6), dtype=np.float32)
        else:
            dets = np.asarray(detections, dtype=np.float32).reshape(-1, 6)

        # 1) Uoc luong chuyen dong camera (GMC)
        ego_mag = 0.0
        H_affine = np.eye(2, 3, dtype=np.float32)
        if frame is not None:
            H_affine, ego_mag = self.gmc.apply(frame, dets)

        # 2) Chieu trang thai Kalman theo chuyen dong camera roi du doan buoc tiep theo
        is_identity = np.allclose(H_affine, np.eye(2, 3, dtype=np.float32), atol=1e-4)
        for trk in self.tracks:
            if not is_identity:
                trk.apply_gmc(H_affine)
            trk.predict()

        # 3) Tach detection theo nguong diem BYTE
        high_mask = dets[:, 4] >= self.high_thresh
        low_mask = (dets[:, 4] >= self.low_thresh) & (~high_mask)
        dets_high = dets[high_mask]
        dets_low = dets[low_mask]

        # Vong 1: Ghep tat ca track voi detection diem cao (dung Buffered IoU)
        matches_1, unmatched_t1, unmatched_d1 = self._associate(
            self.tracks, dets_high, iou_thresh=self.match_thresh_1, biou_buffer=self.biou_buffer
        )
        for t_idx, d_idx in matches_1:
            d = dets_high[d_idx]
            self.tracks[t_idx].update(d[:4], d[4], int(d[5]), self.frame_count)

        # Vong 2 (BYTE): Ghep cac track dang active chua khop voi detection diem thap (cuu vat the mo/khuat)
        rem_tracks_idx = [i for i in unmatched_t1 if self.tracks[i].time_since_update <= 2]
        rem_tracks = [self.tracks[i] for i in rem_tracks_idx]
        matches_2, _, _ = self._associate(
            rem_tracks, dets_low, iou_thresh=self.match_thresh_2, biou_buffer=self.biou_buffer
        )
        for local_t, d_idx in matches_2:
            d = dets_low[d_idx]
            self.tracks[rem_tracks_idx[local_t]].update(d[:4], d[4], int(d[5]), self.frame_count)

        # Khoi tao track moi tu detection diem cao chua khop
        for d_idx in unmatched_d1:
            d = dets_high[d_idx]
            if d[4] >= self.new_track_thresh:
                self.tracks.append(KalmanBoxTrack(d[:4], d[4], int(d[5]), self.frame_count))

        # Loai bo cac track mat dau qua max_age khung
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # Xuat ket qua track dang active
        outputs = []
        for t in self.tracks:
            if t.time_since_update == 0 and (t.hits >= self.min_hits or self.frame_count <= self.min_hits):
                box = t.to_xyxy()
                outputs.append([box[0], box[1], box[2], box[3], t.track_id, t.score, t.cls_id])

        if not outputs:
            return np.empty((0, 7), dtype=np.float32), ego_mag
        return np.asarray(outputs, dtype=np.float32), ego_mag
