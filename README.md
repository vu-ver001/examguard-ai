# ExamGuard AI - Hệ thống Giám sát & Phát hiện Gian lận Thi cử 🎓

![ExamGuard AI Banner](web/banner.png) *(Ảnh minh họa giao diện)*

ExamGuard AI là một hệ thống giám sát thi cử trực tuyến/trực tiếp sử dụng trí tuệ nhân tạo. Hệ thống kết hợp **YOLOv8** (Nhận diện vật thể: Điện thoại, Tài liệu, Tai nghe) và **YOLOv8-Pose** (Phân tích tư thế: Quay đầu, Nhìn xuống, Tay che tai) theo thời gian thực để tự động phát hiện các hành vi gian lận. Bao gồm một **Dashboard Web HTML5/JS** chuyên nghiệp kèm Flask backend.

---

## ✨ Tính năng nổi bật

1. **Nhận diện Vật thể (Object Detection)**: Phát hiện điện thoại, tài liệu/phao thi, tai nghe bằng YOLOv8.
2. **Phân tích Hành vi (Pose Analysis)**: Phát hiện quay ngang/dọc, nhìn xuống bàn quá lâu, hoặc hành vi đưa tay lên tai (chuẩn bị dùng tai nghe siêu nhỏ).
3. **Fusion Engine & Chấm điểm Rủi ro (Risk Scoring)**: Thuật toán đánh giá rủi ro thông minh, cộng dồn điểm theo trọng số để tránh báo động giả (False Positives).
4. **Chụp ảnh Bằng chứng (Snapshots)**: Tự động cắt và lưu lại khung hình có cảnh báo HIGH/CRITICAL (kèm bounding box) để làm bằng chứng.
5. **Dashboard Giám sát Web-based**:
   - Giao diện Dark-mode Glassmorphism chuyên nghiệp.
   - Stream luồng Video Camera thời gian thực (đã vẽ cảnh báo).
   - Log sự kiện nẩy liên tục theo thời gian thực qua Server-Sent Events (SSE).
   - Biểu đồ theo dõi rủi ro và các chỉ số hiệu suất.

---

## 🛠 Cài đặt & Khởi chạy

### 1. Yêu cầu hệ thống
- Python 3.9 - 3.12 (Khuyên dùng Python 3.10 hoặc 3.11)
- Webcam (Hoặc có sẵn file video để test)

### 2. Cài đặt môi trường
```bash
# Clone repository
git clone https://github.com/your-username/examguard-ai.git
cd examguard-ai

# Tạo và kích hoạt môi trường ảo (Windows)
python -m venv venv
venv\Scripts\activate

# Hoặc (macOS/Linux)
python3 -m venv venv
source venv/bin/activate

# Cài đặt thư viện
pip install -r requirements.txt
```

### 3. Tải Pre-trained Models
Mặc định hệ thống sử dụng YOLOv8 Nano. Các file model sẽ tự động tải về khi chạy lần đầu, hoặc bạn có thể tải tay:
- `yolov8n.pt`
- `yolov8n-pose.pt`
(Đặt ở thư mục gốc của dự án).

### 4. Bật Server Web Dashboard (Khuyên dùng)
Giao diện dễ sử dụng nhất cho báo cáo/demo:
```bash
python src/web_server.py
```
👉 Sau đó mở trình duyệt tại: **[http://localhost:5000](http://localhost:5000)**
Bấm **Bật Camera (qua Server)** → **Bắt đầu** để trải nghiệm.

### 5. (Tùy chọn) Chạy giao diện OpenCV truyền thống
```bash
cd src
python main.py
```

---

## 📁 Cấu trúc thư mục

```text
examguard-ai/
├── src/
│   ├── main.py               # Chạy offline giao diện OpenCV
│   ├── web_server.py         # Flask Server (Streaming & SSE)
│   ├── config.py             # File cấu hình (Chỉnh độ nhạy AI tại đây)
│   ├── yolo_detector.py      # Module nhận diện điện thoại, đồ vật (YOLOv8)
│   ├── mediapipe_analyzer.py # Module phân tích quay đầu, tư thế (YOLO-Pose)
│   ├── fusion_engine.py      # Thuật toán tổng hợp điểm rủi ro
│   ├── alert_logger.py       # Module ghi log CSV
│   └── display_ui.py         # Vẽ khung viền, HUD lên video
├── web/
│   └── index.html            # Giao diện Dashboard Control Panel
├── train/
│   ├── train_yolo.py         # Script để tự train lại Model YOLO vật thể
│   ├── train_phone.py        # Script train tự động cho dữ liệu Phone
│   └── resume_phone.py       # Script tiếp tục train khi bị gián đoạn
├── logs/                     # Chứa các file CSV lịch sử vi phạm
├── snapshots/                # Chứa ảnh bằng chứng cắt ra khi vi phạm
├── dataset/                  # Chứa script tải open-images/roboflow dataset
├── requirements.txt          # Danh sách thư viện
└── README.md                 # Tài liệu hướng dẫn
```

---

## ⚙️ Cấu hình độ nhạy AI (Tuning)

Hệ thống có thể được làm nhạy hơn hoặc bớt nhạy bằng cách sửa các biến trong file `src/config.py`:

```python
# Mức quay đầu (càng bé càng dễ báo động)
HEAD_TURN_RATIO_THRESHOLD = 0.55
HEAD_TURN_FRAMES_NEEDED   = 5

# Mức độ cúi mặt (càng bé càng dễ bắt)
HEAD_DOWN_RATIO_THRESHOLD = 0.5

# Khoảng cách bàn tay và tai (phát hiện bấm tai nghe siêu nhỏ)
HAND_EAR_DISTANCE_THRESHOLD = 0.20
```

---

## 🏋️ Huấn luyện dữ liệu riêng (Custom Training)

YOLOv8 mặc định có thể bắt Điện thoại khá tốt, nhưng chưa có class "Tài liệu" và "Tai nghe". Để hệ thống phát hiện tốt nhất, bạn cần Train lại bằng dataset riêng:

1. Tải bộ Dataset (ví dụ từ Roboflow).
2. Sửa `train/train_phone.py` để trỏ vào thư mục dataset của bạn.
3. Chạy lệnh:
   ```bash
   python train/train_phone.py
   ```
4. Đổi đường dẫn `YOLO_CUSTOM_MODEL` trong `src/config.py` sang file `best.pt` vừa train.

---

## 📄 License
Dự án này là mã nguồn mở. Có thể sử dụng tự do cho mục đích học tập và báo cáo.
