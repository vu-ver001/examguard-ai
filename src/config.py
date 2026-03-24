# ============================================================
# config.py - Centralized Configuration
# Cheating Detection System v2.0
# ============================================================

import os

# ─── Paths ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# YOLO Model paths
YOLO_POSE_MODEL = os.path.join(BASE_DIR, "yolov8n-pose.pt")
YOLO_DET_MODEL  = os.path.join(BASE_DIR, "yolov8n.pt")

# Custom trained model (after training)
YOLO_CUSTOM_MODEL = os.path.join(MODEL_DIR, "cheating_best.pt")

# ─── Camera / Video ───────────────────────────────────────
CAMERA_INDEX = 0          # 0 = laptop webcam, 1 = external
FRAME_WIDTH  = 1280
FRAME_HEIGHT = 720
TARGET_FPS   = 30

# ─── YOLO Detection ───────────────────────────────────────
YOLO_CONF_THRESHOLD = 0.45      # Confidence threshold
YOLO_IOU_THRESHOLD  = 0.45      # NMS IoU threshold

# COCO class IDs we care about (default model)
COCO_CLASSES = {
    67: "cell phone",
    73: "book",
    26: "backpack",
    27: "umbrella",   # Sometimes confused with earphone wire
}

# Custom trained classes (your model after training)
CUSTOM_CLASSES = {
    0: "earphone",
    1: "phone",
    2: "cheat_sheet",
}

# ─── MediaPipe ────────────────────────────────────────────
MP_POSE_CONFIDENCE      = 0.6   # Minimum detection confidence
MP_POSE_TRACKING        = 0.5   # Minimum tracking confidence
MP_HANDS_MAX_NUM        = 2     # Max hands to detect
MP_HANDS_CONFIDENCE     = 0.6
MP_FACE_MAX_NUM         = 1
MP_FACE_CONFIDENCE      = 0.7

# ─── Alert Thresholds (Behavior Rules) ────────────────────
# Head turn: ratio of nose offset to eye distance
HEAD_TURN_RATIO_THRESHOLD = 0.55   # >0.55 = turning head
HEAD_TURN_FRAMES_NEEDED   = 5      # Must persist N frames to trigger alert

# Head tilt DOWN: nose below eyes baseline
HEAD_DOWN_RATIO_THRESHOLD = 0.5
HEAD_DOWN_FRAMES_NEEDED   = 10

# Hand near ears (earphone gesture)
HAND_EAR_DISTANCE_THRESHOLD = 0.20  # Normalized (0-1 frame)

# Looking away (one eye significantly less visible than other)
EYE_VISIBILITY_DIFF = 0.3

# ─── Scoring / Fusion ─────────────────────────────────────
# Points assigned to each event
SCORE_WEIGHTS = {
    "phone_detected":       10,
    "earphone_detected":    8,
    "cheat_sheet_detected": 7,
    "looking_away":         4,
    "head_down_long":       3,
    "hand_near_ear":        5,
    "hand_suspicious":      3,
}

ALERT_SCORE_LOW    = 3    # Yellow warning
ALERT_SCORE_MEDIUM = 7    # Orange alert
ALERT_SCORE_HIGH   = 10   # Red critical

# Score decays over time (frames) to avoid persistent false alerts
SCORE_DECAY_FRAMES = 30   # Reset score after 1 sec if no events

# ─── UI Display ───────────────────────────────────────────
FONT_SCALE   = 0.65
FONT_THICK   = 2

COLOR_OK     = (0, 200, 0)      # Green
COLOR_WARN   = (0, 165, 255)    # Orange
COLOR_ALERT  = (0, 0, 255)      # Red
COLOR_INFO   = (200, 200, 200)  # Gray

ALERT_LEVEL_COLORS = {
    "LOW":      (0, 165, 255),   # Orange
    "MEDIUM":   (0, 60, 255),    # Deep orange-red
    "HIGH":     (0, 0, 255),     # Red
    "CRITICAL": (180, 0, 255),   # Purple-red
}

# ─── Logging ──────────────────────────────────────────────
LOG_TO_FILE    = True
LOG_FILE_PATH  = os.path.join(LOG_DIR, "cheating_log.csv")
LOG_VIDEO_PATH = os.path.join(LOG_DIR, "session_record.avi")
SAVE_VIDEO     = False   # Set True to record session
