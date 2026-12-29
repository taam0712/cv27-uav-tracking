# -*- coding: utf-8 -*-
"""
Module Bù chuyển động camera toàn cục (Global Motion Compensation - GMC) cho video UAV.
Hỗ trợ 4 chế độ để phục vụ trực tiếp Ablation Study của CV-27:
  1) none                : Không bù chuyển động camera (Baseline ByteTrack)
  2) sparse_optflow      : Lucas-Kanade Sparse Optical Flow + RANSAC Affine (full/downscaled)
  3) orb                 : ORB Keypoints + BFMatcher + RANSAC Affine
  4) adaptive_downscaled : ĐỀ XUẤT NHÓM 16 — thu nhỏ khung hình (0.5x), đo nhanh biên độ dịch chuyển
                           khung hình trước; nếu UAV gần như đứng yên (< motion_threshold) thì bỏ qua
                           ước lượng affine nặng để tăng FPS, ngược lại tính affine chuẩn và quy đổi
                           về hệ tọa độ ảnh gốc.
"""
from typing import Optional, Tuple

import cv2
import numpy as np


class GlobalMotionCompensator:
    def __init__(
        self,
        method: str = "adaptive_downscaled",
        downscale: float = 0.5,
        motion_threshold: float = 1.5,
        max_corners: int = 400,
    ):
        assert method in {"none", "sparse_optflow", "orb", "adaptive_downscaled"}, f"GMC method khong hop le: {method}"
        self.method = method
        self.downscale = float(downscale)
        self.motion_threshold = float(motion_threshold)
        self.max_corners = int(max_corners)

        self.prev_gray: Optional[np.ndarray] = None
        self.prev_kp = None
        self.prev_des = None
        self.prev_small_probe: Optional[np.ndarray] = None

        self.orb = cv2.ORB_create(nfeatures=max_corners) if method == "orb" else None
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True) if method == "orb" else None

        # Thong ke so khung duoc bo qua (skip) o che do adaptive de bao cao trong Overleaf
        self.total_frames = 0
        self.skipped_frames = 0

    def reset(self):
        self.prev_gray = None
        self.prev_kp = None
        self.prev_des = None
        self.prev_small_probe = None
        self.total_frames = 0
        self.skipped_frames = 0

    def _preprocess(self, frame: np.ndarray, scale: float) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if scale < 1.0:
            h, w = gray.shape[:2]
            gray = cv2.resize(gray, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        return gray

    def _build_mask(self, shape: Tuple[int, int], detections: Optional[np.ndarray], scale: float) -> np.ndarray:
        """Che vung chua doi tuong chuyen dong (foreground) de chi lay diem nen (background)."""
        h, w = shape
        mask = np.full((h, w), 255, dtype=np.uint8)
        if detections is not None and len(detections) > 0:
            for det in detections:
                x1, y1, x2, y2 = det[:4] * scale
                ix1 = max(0, int(x1))
                iy1 = max(0, int(y1))
                ix2 = min(w, int(x2))
                iy2 = min(h, int(y2))
                if ix2 > ix1 and iy2 > iy1:
                    mask[iy1:iy2, ix1:ix2] = 0
        return mask

    @staticmethod
    def _estimate_ego_magnitude(H: np.ndarray, img_w: int, img_h: int) -> float:
        """Tinh bien do dich chuyen trung binh (px) tai 4 goc + tam anh do ma tran affine H gay ra."""
        pts = np.array([
            [0.0, 0.0],
            [img_w - 1.0, 0.0],
            [0.0, img_h - 1.0],
            [img_w - 1.0, img_h - 1.0],
            [img_w * 0.5, img_h * 0.5],
        ], dtype=np.float32)
        warped = pts @ H[:, :2].T + H[:, 2]
        disp = np.linalg.norm(warped - pts, axis=1)
        return float(np.mean(disp))

    def _estimate_sparse_optflow(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        mask: np.ndarray,
        scale: float,
    ) -> np.ndarray:
        H = np.eye(2, 3, dtype=np.float32)
        prev_pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=0.01,
            minDistance=8,
            mask=mask,
            blockSize=3,
        )
        if prev_pts is None or len(prev_pts) < 6:
            return H

        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
        if curr_pts is None or status is None:
            return H

        valid = status.ravel() == 1
        p0 = prev_pts[valid].reshape(-1, 2)
        p1 = curr_pts[valid].reshape(-1, 2)
        if len(p0) < 6:
            return H

        M, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None:
            return H

        H = M.astype(np.float32)
        # Quy doi thanh phan tinh tien ve do phan giai goc
        H[0, 2] /= scale
        H[1, 2] /= scale
        return H

    def _estimate_orb(self, curr_gray: np.ndarray, mask: np.ndarray, scale: float) -> np.ndarray:
        H = np.eye(2, 3, dtype=np.float32)
        kp, des = self.orb.detectAndCompute(curr_gray, mask)
        if self.prev_des is None or des is None or len(kp) < 6 or len(self.prev_kp) < 6:
            self.prev_kp, self.prev_des = kp, des
            return H

        matches = self.bf.match(self.prev_des, des)
        matches = sorted(matches, key=lambda m: m.distance)[: min(len(matches), 150)]
        if len(matches) >= 6:
            p0 = np.float32([self.prev_kp[m.queryIdx].pt for m in matches])
            p1 = np.float32([kp[m.trainIdx].pt for m in matches])
            M, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            if M is not None:
                H = M.astype(np.float32)
                H[0, 2] /= scale
                H[1, 2] /= scale

        self.prev_kp, self.prev_des = kp, des
        return H

    def apply(self, frame: np.ndarray, detections: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
        """
        Tra ve:
          H (2x3 float32): Ma tran affine bien doi toa do tu frame (t-1) -> frame (t)
          ego_mag (float): Cuong do dich chuyen nen uoc luong (px)
        """
        self.total_frames += 1
        img_h, img_w = frame.shape[:2]
        identity = np.eye(2, 3, dtype=np.float32)

        if self.method == "none":
            return identity, 0.0

        scale = 1.0 if self.method in {"sparse_optflow", "orb"} and self.downscale >= 1.0 else self.downscale
        curr_gray = self._preprocess(frame, scale)

        if self.prev_gray is None:
            self.prev_gray = curr_gray
            if self.method == "orb":
                mask = self._build_mask(curr_gray.shape[:2], detections, scale)
                self.prev_kp, self.prev_des = self.orb.detectAndCompute(curr_gray, mask)
            elif self.method == "adaptive_downscaled":
                self.prev_small_probe = cv2.resize(curr_gray, (160, 90), interpolation=cv2.INTER_AREA)
            return identity, 0.0

        # Che do DE XUAT (adaptive_downscaled): Kiem tra nhanh phase correlation tren anh 160x90
        if self.method == "adaptive_downscaled":
            curr_probe = cv2.resize(curr_gray, (160, 90), interpolation=cv2.INTER_AREA)
            shift, response = cv2.phaseCorrelate(
                np.float32(self.prev_small_probe),
                np.float32(curr_probe),
            )
            est_dx = shift[0] * (img_w / 160.0)
            est_dy = shift[1] * (img_h / 90.0)
            quick_mag = float(np.hypot(est_dx, est_dy))
            self.prev_small_probe = curr_probe

            # Neu camera gan nhu dung yen & do tin cay phase correlate tot -> bo qua RANSAC nang
            if quick_mag < self.motion_threshold and response > 0.25:
                self.skipped_frames += 1
                self.prev_gray = curr_gray
                return identity, quick_mag

            mask = self._build_mask(curr_gray.shape[:2], detections, scale)
            H = self._estimate_sparse_optflow(self.prev_gray, curr_gray, mask, scale)
            self.prev_gray = curr_gray
            return H, self._estimate_ego_magnitude(H, img_w, img_h)

        mask = self._build_mask(curr_gray.shape[:2], detections, scale)
        if self.method == "sparse_optflow":
            H = self._estimate_sparse_optflow(self.prev_gray, curr_gray, mask, scale)
        else:
            H = self._estimate_orb(curr_gray, mask, scale)

        self.prev_gray = curr_gray
        return H, self._estimate_ego_magnitude(H, img_w, img_h)
