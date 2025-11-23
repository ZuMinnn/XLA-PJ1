"""
Cấu hình cho hệ thống điểm danh
"""
import os

# Đường dẫn cơ bản
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Đường dẫn model và dữ liệu
MODEL_PATH = os.path.join(BASE_DIR, "model", "facemodel1.keras")
ATTENDANCE_FILE = os.path.join(BASE_DIR, "attendance.csv")
CAPTURED_FACES_DIR = os.path.join(BASE_DIR, "captured_faces")
DOWNLOADED_DATASET_DIR = os.path.join(BASE_DIR, "downloaded_dataset")

# Cấu hình nhận diện
IMG_SIZE = (112, 112)
CONFIDENCE_THRESHOLD = 0.7  # Ngưỡng confidence tối thiểu (0-1)
COOLDOWN_SECONDS = 300  # 5 phút cooldown để tránh điểm danh trùng

# Cấu hình camera
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Cấu hình UI
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 800
PRIMARY_COLOR = "#1976D2"
SUCCESS_COLOR = "#4CAF50"
ERROR_COLOR = "#E53935"
WARNING_COLOR = "#FF9800"
