# ============================================================
# train_phone.py - Train YOLOv8 với dataset Phone Detection
# Dataset: c:\Users\T14s Gen 3\Downloads\Phone Detection.yolov8
# ============================================================
# Cách dùng:
#   Từ thư mục gốc project:
#   venv\Scripts\python.exe train\train_phone.py
# ============================================================

import os
import shutil
import random
import yaml
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────
# Đường dẫn
# ─────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_SRC  = r"C:\Users\T14s Gen 3\Downloads\Phone Detection.yolov8"
DATASET_DEST = os.path.join(BASE_DIR, "dataset", "phone_detection")
MODEL_OUT    = os.path.join(BASE_DIR, "models")

# ─────────────────────────────────────────────────────────
# Bước 1: Sao chép dataset + tự tạo split train/val
# ─────────────────────────────────────────────────────────
def prepare_dataset():
    """
    Dataset gốc chỉ có folder train/ → tự chia 80% train / 20% val.
    """
    src_images = os.path.join(DATASET_SRC, "train", "images")
    src_labels = os.path.join(DATASET_SRC, "train", "labels")

    for split in ["train", "val"]:
        os.makedirs(os.path.join(DATASET_DEST, "images", split), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DEST, "labels", split), exist_ok=True)

    # Lấy danh sách ảnh
    all_imgs = [f for f in os.listdir(src_images) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.seed(42)
    random.shuffle(all_imgs)

    split_idx = int(len(all_imgs) * 0.8)
    splits = {
        "train": all_imgs[:split_idx],
        "val":   all_imgs[split_idx:],
    }

    for split, files in splits.items():
        for img_file in files:
            # Copy ảnh
            shutil.copy2(
                os.path.join(src_images, img_file),
                os.path.join(DATASET_DEST, "images", split, img_file)
            )
            # Copy label tương ứng (.txt)
            label_file = os.path.splitext(img_file)[0] + ".txt"
            lbl_src = os.path.join(src_labels, label_file)
            if os.path.exists(lbl_src):
                shutil.copy2(
                    lbl_src,
                    os.path.join(DATASET_DEST, "labels", split, label_file)
                )

    print(f"[Prep] Train: {len(splits['train'])} ảnh | Val: {len(splits['val'])} ảnh")
    return splits

# ─────────────────────────────────────────────────────────
# Bước 2: Tạo data.yaml đúng format
# ─────────────────────────────────────────────────────────
def create_yaml():
    yaml_data = {
        "path": DATASET_DEST.replace("\\", "/"),
        "train": "images/train",
        "val":   "images/val",
        "nc":    1,
        "names": {0: "phone"},   # Chỉ giữ class phone, bỏ ProductRecog
    }

    yaml_path = os.path.join(DATASET_DEST, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_data, f, default_flow_style=False, allow_unicode=True)
    print(f"[Prep] data.yaml tạo tại: {yaml_path}")
    return yaml_path

# ─────────────────────────────────────────────────────────
# Bước 3: Train
# ─────────────────────────────────────────────────────────
def train(yaml_path: str):
    print("\n[Train] Bắt đầu training...")
    print("[Train] Model: YOLOv8n (nano) - phù hợp CPU")
    print("[Train] Dataset: Phone Detection (Roboflow)\n")

    model = YOLO("yolov8n.pt")   # Transfer learning từ COCO

    results = model.train(
        data=yaml_path,
        epochs=80,              # 80 epoch là đủ cho dataset ~90 ảnh
        imgsz=640,
        batch=8,                # Batch nhỏ hơn vì dataset nhỏ
        lr0=0.01,
        lrf=0.1,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        patience=20,            # Early stop sau 20 epoch không cải thiện
        device="cpu",           # Đổi "0" nếu có GPU NVIDIA
        workers=2,
        project=MODEL_OUT,
        name="phone_v1",
        save=True,
        save_period=20,
        val=True,
        plots=True,
        # Augmentation (giúp nhiều khi dataset nhỏ)
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.5,             # Giảm mosaic vì dataset nhỏ
        mixup=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        copy_paste=0.0,
    )

    print("\n[Train] ✅ Training xong!")

# ─────────────────────────────────────────────────────────
# Bước 4: Evaluate
# ─────────────────────────────────────────────────────────
def evaluate(yaml_path: str):
    best_model_path = os.path.join(MODEL_OUT, "phone_v1", "weights", "best.pt")

    if not os.path.exists(best_model_path):
        print("[Eval] Chưa có model, bỏ qua evaluate.")
        return

    print("\n[Eval] Đang validate model tốt nhất...")
    model = YOLO(best_model_path)
    metrics = model.val(data=yaml_path)

    print("\n" + "="*50)
    print("  KẾT QUẢ ĐÁNH GIÁ")
    print("="*50)
    print(f"  mAP@0.5:      {metrics.box.map50:.4f}  (mục tiêu ≥ 0.80)")
    print(f"  mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"  Precision:    {metrics.box.mp:.4f}  (mục tiêu ≥ 0.85)")
    print(f"  Recall:       {metrics.box.mr:.4f}  (mục tiêu ≥ 0.80)")
    print("="*50)
    print(f"\n  Model tốt nhất: {best_model_path}")
    print(f"\n  Sau khi train xong, copy model vào models/cheating_best.pt")
    print(f"  rồi bật custom model trong main.py:\n")
    print(f"    detector = YOLODetector(use_custom_model=True)")

# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("="*55)
    print("  PHONE DETECTION - YOLO Training Pipeline")
    print("="*55)

    print("\n[Step 1] Chuẩn bị dataset...")
    splits = prepare_dataset()

    print("\n[Step 2] Tạo data.yaml...")
    yaml_path = create_yaml()

    print("\n[Step 3] Training...")
    train(yaml_path)

    print("\n[Step 4] Đánh giá...")
    evaluate(yaml_path)

    print("\n✅ Hoàn tất! Kiểm tra thư mục models/phone_v1/")
