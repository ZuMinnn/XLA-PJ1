import cv2
import os
from mtcnn import MTCNN

# ==============================
# CẤU HÌNH
# ==============================
# Sử dụng đường dẫn tương đối
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

student_name = "Tran_Minh_Vu"  # <--- đổi tên sinh viên tại đây
save_dir = os.path.join(BASE_DIR, "captured_faces", student_name)
os.makedirs(save_dir, exist_ok=True)

img_size = (112, 112)  # kích thước chuẩn cho CNN
detector = MTCNN()


cam = cv2.VideoCapture(0)

print("📌 Auto Detect → Crop → Save")
print("📸 Ảnh sẽ tự động lưu mỗi khi phát hiện mặt")
print("❌ Nhấn Q để thoát")

img_count = 0

while True:
    ret, frame = cam.read()
    if not ret:
        print("❌ Không đọc được webcam")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb_frame)

    # Nếu phát hiện mặt
    for face in faces:
        x, y, w, h = face['box']

        # Giới hạn bounding box trong kích thước ảnh
        x, y = max(0, x), max(0, y)
        cropped = frame[y:y+h, x:x+w]

        # Chỉ lưu nếu crop hợp lệ
        if cropped.size == 0:
            continue

        # Resize
        cropped = cv2.resize(cropped, img_size)

        # Lưu ảnh
        img_path = os.path.join(save_dir, f"{student_name}_{img_count}.jpg")
        cv2.imwrite(img_path, cropped)
        img_count += 1

        # Vẽ bounding box trên màn hình
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Hiển thị webcam
    cv2.imshow("Auto Capture Face", frame)

    # Nhấn Q để thoát
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("👋 Kết thúc!")
        break

cam.release()
cv2.destroyAllWindows()
