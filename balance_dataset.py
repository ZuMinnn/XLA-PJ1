"""
Script cân bằng dataset - Augment ảnh cho class có ít ảnh
"""
import os
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAPTURED_FACES_DIR = os.path.join(BASE_DIR, "captured_faces")
TARGET_COUNT = 100  # Số ảnh mục tiêu cho mỗi class

def augment_image(image):
    """Tạo ảnh augmented từ ảnh gốc"""
    augmented_images = []
    
    # 1. Flip ngang
    flipped = cv2.flip(image, 1)
    augmented_images.append(flipped)
    
    # 2. Điều chỉnh brightness
    pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    # Tăng sáng
    enhancer = ImageEnhance.Brightness(pil_img)
    bright = enhancer.enhance(1.2)
    augmented_images.append(cv2.cvtColor(np.array(bright), cv2.COLOR_RGB2BGR))
    
    # Giảm sáng
    dark = enhancer.enhance(0.8)
    augmented_images.append(cv2.cvtColor(np.array(dark), cv2.COLOR_RGB2BGR))
    
    # 3. Điều chỉnh contrast
    enhancer = ImageEnhance.Contrast(pil_img)
    high_contrast = enhancer.enhance(1.3)
    augmented_images.append(cv2.cvtColor(np.array(high_contrast), cv2.COLOR_RGB2BGR))
    
    # 4. Xoay nhẹ
    h, w = image.shape[:2]
    
    # Xoay trái 5 độ
    M = cv2.getRotationMatrix2D((w//2, h//2), 5, 1)
    rotated_left = cv2.warpAffine(image, M, (w, h))
    augmented_images.append(rotated_left)
    
    # Xoay phải 5 độ
    M = cv2.getRotationMatrix2D((w//2, h//2), -5, 1)
    rotated_right = cv2.warpAffine(image, M, (w, h))
    augmented_images.append(rotated_right)
    
    # 5. Thêm noise nhẹ
    noise = np.random.randint(0, 25, image.shape, dtype=np.uint8)
    noisy = cv2.add(image, noise)
    augmented_images.append(noisy)
    
    # 6. Gaussian blur nhẹ
    blurred = cv2.GaussianBlur(image, (3, 3), 0)
    augmented_images.append(blurred)
    
    return augmented_images


def balance_dataset():
    """Cân bằng dataset bằng augmentation"""
    print("\n" + "="*70)
    print("⚖️  CÂN BẰNG DATASET")
    print("="*70)
    
    if not os.path.exists(CAPTURED_FACES_DIR):
        print("❌ Không tìm thấy thư mục captured_faces!")
        return
    
    students = [d for d in os.listdir(CAPTURED_FACES_DIR) 
                if os.path.isdir(os.path.join(CAPTURED_FACES_DIR, d))]
    
    if not students:
        print("❌ Không có dữ liệu sinh viên!")
        return
    
    # Đếm số ảnh của mỗi sinh viên
    student_counts = {}
    for student in students:
        folder_path = os.path.join(CAPTURED_FACES_DIR, student)
        images = [f for f in os.listdir(folder_path) 
                 if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        student_counts[student] = len(images)
    
    max_count = max(student_counts.values())
    target = max(TARGET_COUNT, max_count)
    
    print(f"\n🎯 Mục tiêu: {target} ảnh/sinh viên\n")
    
    for student in students:
        folder_path = os.path.join(CAPTURED_FACES_DIR, student)
        current_count = student_counts[student]
        
        if current_count >= target:
            print(f"✅ {student:<30} {current_count} ảnh - Đã đủ")
            continue
        
        needed = target - current_count
        print(f"⚙️  {student:<30} {current_count} → {target} ảnh (cần thêm {needed})")
        
        # Load tất cả ảnh hiện có
        images = [f for f in os.listdir(folder_path) 
                 if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        augmented_count = 0
        
        while current_count + augmented_count < target:
            # Random chọn ảnh gốc
            img_name = random.choice(images)
            img_path = os.path.join(folder_path, img_name)
            
            try:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                # Augment
                aug_images = augment_image(img)
                
                # Lưu các ảnh augmented
                for aug_img in aug_images:
                    if current_count + augmented_count >= target:
                        break
                    
                    save_path = os.path.join(
                        folder_path, 
                        f"{student}_aug_{augmented_count}.jpg"
                    )
                    cv2.imwrite(save_path, aug_img)
                    augmented_count += 1
                
            except Exception as e:
                print(f"   ⚠️  Lỗi khi xử lý {img_name}: {e}")
        
        print(f"   ✔ Đã tạo thêm {augmented_count} ảnh")
    
    print("\n" + "="*70)
    print("✅ HOÀN TẤT CÂN BẰNG DATASET!")
    print("="*70)
    print("\n💡 Bước tiếp theo:")
    print("   1. Chạy: python check_dataset.py  (Kiểm tra lại)")
    print("   2. Chạy: python prepare_training_data.py  (Chuẩn bị data)")
    print("   3. Chạy: python train_model.py  (Train model mới)")
    print()


if __name__ == "__main__":
    balance_dataset()
