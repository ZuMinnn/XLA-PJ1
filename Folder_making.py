import cv2
import os
from mtcnn import MTCNN

# ==============================
# CẤU HÌNH
# ==============================

# Sử dụng đường dẫn tương đối
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Folder chứa ảnh gốc
student_name = "Brad_Pitt"  # <--- SỬA TẠI ĐÂY
input_folder = os.path.join(BASE_DIR, "downloaded_dataset", "Brad Pitt")  # <--- SỬA TẠI ĐÂY

# Folder lưu ảnh sau khi crop
save_dir = os.path.join(BASE_DIR, "captured_faces", student_name)
os.makedirs(save_dir, exist_ok=True)

img_size = (112, 112)   # kích thước chuẩn cho CNN
detector = MTCNN()

print("📌 Đang xử lý ảnh trong folder...")
print(f"➡ Input folder: {input_folder}")
print(f"➡ Output folder: {save_dir}")

img_count = 0

# ==============================
# XỬ LÝ ẢNH
# ==============================
for filename in os.listdir(input_folder):
    if not filename.lower().endswith(('.jpg', '.png', '.jpeg')):
        continue

    img_path = os.path.join(input_folder, filename)
    img = cv2.imread(img_path)

    if img is None:
        print("❌ Không đọc được ảnh:", img_path)
        continue

    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb_img)

    if len(faces) == 0:
        print("⚠ Không phát hiện mặt trong:", filename)
        continue

    for face in faces:
        x, y, w, h = face['box']
        x, y = max(0, x), max(0, y)

        cropped = img[y:y+h, x:x+w]
        if cropped.size == 0:
            continue

        cropped = cv2.resize(cropped, img_size)

        save_path = os.path.join(save_dir, f"{student_name}_{img_count}.jpg")
        cv2.imwrite(save_path, cropped)

        img_count += 1
        print("✔ Lưu:", save_path)

print("\n🎉 Hoàn tất!")
print(f"👉 Tổng số ảnh đã lưu: {img_count}")
