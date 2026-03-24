# ============================================================
# mediapipe_analyzer.py - Pose & Hands Analyzer
# Dùng YOLOv8-Pose (thay MediaPipe) + MediaPipe Tasks API cho Hands
# Tương thích hoàn toàn với MediaPipe 0.10.30+
# ============================================================

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    YOLO_POSE_MODEL,
    HEAD_TURN_RATIO_THRESHOLD, HEAD_TURN_FRAMES_NEEDED,
    HEAD_DOWN_RATIO_THRESHOLD, HEAD_DOWN_FRAMES_NEEDED,
    HAND_EAR_DISTANCE_THRESHOLD,
    COLOR_WARN, COLOR_ALERT,
)

# ── YOLOv8-Pose Keypoint Indices ───────────────────────────
# 0=nose, 1=L eye, 2=R eye, 3=L ear, 4=R ear
# 5=L shoulder, 6=R shoulder
# 7=L elbow, 8=R elbow
# 9=L wrist, 10=R wrist
# 11=L hip, 12=R hip
KP_NOSE    = 0
KP_L_EYE  = 1
KP_R_EYE  = 2
KP_L_EAR  = 3
KP_R_EAR  = 4
KP_L_SHLDR = 5
KP_R_SHLDR = 6
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP   = 11
KP_R_HIP   = 12


class MediaPipeAnalyzer:
    """
    Phân tích tư thế và cử chỉ bằng YOLOv8-Pose.
    Thay thế MediaPipe Pose bằng YOLO (không cần model download thêm).
    """

    def __init__(self):
        print("[PoseAnalyzer] Loading YOLOv8-Pose model...")
        self.pose_model = YOLO(YOLO_POSE_MODEL)

        # Frame counters
        self._head_turn_counter = 0
        self._head_down_counter = 0
        print("[PoseAnalyzer] Ready.")

    def _get_kp(self, kps: np.ndarray, idx: int):
        """
        Lấy keypoint tại index idx.
        kps shape: (N_kp, 3) → [x_norm, y_norm, confidence]
        Trả về (x, y, conf) normalized 0-1.
        """
        if idx >= len(kps):
            return (0.0, 0.0, 0.0)
        return float(kps[idx][0]), float(kps[idx][1]), float(kps[idx][2])

    def analyze(self, frame: np.ndarray) -> dict:
        """
        Phân tích 1 frame bằng YOLOv8-Pose.
        Trả về dict kết quả tương thích với fusion_engine.
        """
        h, w = frame.shape[:2]

        output = {
            "looking_away":    False,
            "head_down":       False,
            "hand_near_ear":   False,
            "hand_suspicious": False,
            "pose_result":     None,   # raw YOLO result
            "hand_result":     None,
            "head_turn_score": 0.0,
        }

        # Chạy YOLO Pose
        results = self.pose_model(frame, verbose=False)
        output["pose_result"] = results

        if results[0].keypoints is None or len(results[0].keypoints.data) == 0:
            return output

        # Lấy person đầu tiên (confidence cao nhất)
        kps_raw = results[0].keypoints.data[0]  # shape: (17, 3) [x_px, y_px, conf]

        # Normalize về 0-1
        kps = kps_raw.cpu().numpy().copy()
        kps[:, 0] /= w
        kps[:, 1] /= h

        nose_x,   nose_y,   nose_c   = self._get_kp(kps, KP_NOSE)
        l_eye_x,  l_eye_y,  l_eye_c  = self._get_kp(kps, KP_L_EYE)
        r_eye_x,  r_eye_y,  r_eye_c  = self._get_kp(kps, KP_R_EYE)
        l_ear_x,  l_ear_y,  l_ear_c  = self._get_kp(kps, KP_L_EAR)
        r_ear_x,  r_ear_y,  r_ear_c  = self._get_kp(kps, KP_R_EAR)
        l_wr_x,   l_wr_y,   l_wr_c   = self._get_kp(kps, KP_L_WRIST)
        r_wr_x,   r_wr_y,   r_wr_c   = self._get_kp(kps, KP_R_WRIST)
        l_hip_x,  l_hip_y,  l_hip_c  = self._get_kp(kps, KP_L_HIP)
        r_hip_x,  r_hip_y,  r_hip_c  = self._get_kp(kps, KP_R_HIP)
        l_sh_x,   l_sh_y,   l_sh_c   = self._get_kp(kps, KP_L_SHLDR)

        # ── Head Turn Detection ────────────────────────────
        if l_eye_c > 0.5 and r_eye_c > 0.5:
            eye_center_x = (l_eye_x + r_eye_x) / 2
            eye_dist = abs(l_eye_x - r_eye_x)
            if eye_dist > 0.01 and nose_c > 0.4:
                turn_ratio = abs(nose_x - eye_center_x) / eye_dist
                output["head_turn_score"] = turn_ratio
                if turn_ratio > HEAD_TURN_RATIO_THRESHOLD:
                    self._head_turn_counter += 1
                else:
                    self._head_turn_counter = max(0, self._head_turn_counter - 2)
        else:
            # Một mắt không thấy → đang quay đầu
            self._head_turn_counter += 1

        if self._head_turn_counter >= HEAD_TURN_FRAMES_NEEDED:
            output["looking_away"] = True

        # ── Head Down Detection ────────────────────────────
        if l_eye_c > 0.4 and r_eye_c > 0.4 and nose_c > 0.4:
            eye_avg_y = (l_eye_y + r_eye_y) / 2
            shoulder_dist = abs(l_sh_y - nose_y) + 1e-5
            if nose_y - eye_avg_y > HEAD_DOWN_RATIO_THRESHOLD * shoulder_dist:
                self._head_down_counter += 1
            else:
                self._head_down_counter = max(0, self._head_down_counter - 1)

        if self._head_down_counter >= HEAD_DOWN_FRAMES_NEEDED:
            output["head_down"] = True

        # ── Hand Near Ear Detection ────────────────────────
        for (wr_x, wr_y, wr_c), (ear_x, ear_y, ear_c) in [
            ((l_wr_x, l_wr_y, l_wr_c), (l_ear_x, l_ear_y, l_ear_c)),
            ((r_wr_x, r_wr_y, r_wr_c), (r_ear_x, r_ear_y, r_ear_c)),
        ]:
            if wr_c > 0.5 and ear_c > 0.4:
                dist = np.hypot(wr_x - ear_x, wr_y - ear_y)
                if dist < HAND_EAR_DISTANCE_THRESHOLD:
                    output["hand_near_ear"] = True

        # ── Suspicious Hand Position ───────────────────────
        if l_hip_c > 0.3 and r_hip_c > 0.3:
            hip_avg_y = (l_hip_y + r_hip_y) / 2
            for wr_y, wr_c in [(l_wr_y, l_wr_c), (r_wr_y, r_wr_c)]:
                if wr_c > 0.5 and wr_y > hip_avg_y + 0.15:
                    output["hand_suspicious"] = True

        return output

    def draw(self, frame: np.ndarray, analysis: dict) -> np.ndarray:
        """Vẽ pose skeleton từ YOLO result lên frame."""
        pose_result = analysis.get("pose_result")

        if pose_result is not None and len(pose_result) > 0:
            # Dùng YOLO built-in annotator (vẽ skeleton tự động)
            annotated = pose_result[0].plot(
                boxes=False,     # Không vẽ bounding box người
                labels=False,
                conf=False,
            )
            # Copy skeleton lên frame gốc (blend nhẹ nhàng)
            frame = cv2.addWeighted(frame, 0.7, annotated, 0.3, 0)

        return frame

    def close(self):
        """Cleanup (không cần gì với YOLO)."""
        pass
