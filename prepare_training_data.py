"""
Script chuẩn bị dữ liệu training
- Resize tất cả ảnh về 112x112
- Normalize pixel values
- Split train/validation
- Data augmentation
"""
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAPTURED_FACES_DIR = os.path.join(BASE_DIR, "captured_faces")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed_dataset")
IMG_SIZE = (112, 112)

def prepare_training_data():
    """Chuẩn bị dữ liệu cho training"""
    print("\n" + "="*70)
    print("🔧 CHUẨN BỊ DỮ LIỆU TRAINING")
    print("="*70)
    
    if not os.path.exists(CAPTURED_FACES_DIR):
        print("❌ Không tìm thấy thư mục captured_faces!")
        return
    
    # Xóa thư mục processed cũ nếu có
    if os.path.exists(PROCESSED_DIR):
        print("\n🗑️  Xóa dữ liệu processed cũ...")
        shutil.rmtree(PROCESSED_DIR)
    
    # Tạo cấu trúc thư mục mới
    train_dir = os.path.join(PROCESSED_DIR, "train")
    val_dir = os.path.join(PROCESSED_DIR, "val")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    students = [d for d in os.listdir(CAPTURED_FACES_DIR) 
                if os.path.isdir(os.path.join(CAPTURED_FACES_DIR, d))]
    
    if not students:
        print("❌ Không có dữ liệu sinh viên!")
        return
    
    print(f"\n📊 Xử lý {len(students)} sinh viên...\n")
    
    total_train = 0
    total_val = 0
    
    for student in students:
        print(f"⚙️  Xử lý: {student}")
        
        # Tạo folders
        train_student_dir = os.path.join(train_dir, student)
        val_student_dir = os.path.join(val_dir, student)
        os.makedirs(train_student_dir, exist_ok=True)
        os.makedirs(val_student_dir, exist_ok=True)
        
        # Load ảnh
        src_folder = os.path.join(CAPTURED_FACES_DIR, student)
        images = [f for f in os.listdir(src_folder) 
                 if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        if len(images) == 0:
            print(f"   ⚠️  Không có ảnh!")
            continue
        
        # Split train/val (80/20)
        train_imgs, val_imgs = train_test_split(images, test_size=0.2, random_state=42)
        
        # Process train images
        train_count = 0
        for img_name in train_imgs:
            try:
                img_path = os.path.join(src_folder, img_name)
                img = cv2.imread(img_path)
                
                if img is None:
                    continue
                
                # Resize về kích thước chuẩn
                img_resized = cv2.resize(img, IMG_SIZE)
                
                # Lưu
                save_path = os.path.join(train_student_dir, img_name)
                cv2.imwrite(save_path, img_resized)
                train_count += 1
                
            except Exception as e:
                print(f"   ⚠️  Lỗi {img_name}: {e}")
        
        # Process val images
        val_count = 0
        for img_name in val_imgs:
            try:
                img_path = os.path.join(src_folder, img_name)
                img = cv2.imread(img_path)
                
                if img is None:
                    continue
                
                # Resize về kích thước chuẩn
                img_resized = cv2.resize(img, IMG_SIZE)
                
                # Lưu
                save_path = os.path.join(val_student_dir, img_name)
                cv2.imwrite(save_path, img_resized)
                val_count += 1
                
            except Exception as e:
                print(f"   ⚠️  Lỗi {img_name}: {e}")
        
        total_train += train_count
        total_val += val_count
        
        print(f"   ✔ Train: {train_count} ảnh | Val: {val_count} ảnh")
    
    print("\n" + "="*70)
    print("✅ HOÀN TẤT CHUẨN BỊ DỮ LIỆU!")
    print("="*70)
    print(f"\n📊 Tổng kết:")
    print(f"   • Training set: {total_train} ảnh")
    print(f"   • Validation set: {total_val} ảnh")
    print(f"   • Tổng cộng: {total_train + total_val} ảnh")
    print(f"   • Số classes: {len(students)}")
    print(f"\n📁 Dữ liệu đã được lưu tại: {PROCESSED_DIR}")
    
    # Tạo file class_names.txt
    class_names_file = os.path.join(PROCESSED_DIR, "class_names.txt")
    with open(class_names_file, "w", encoding="utf-8") as f:
        for student in sorted(students):
            f.write(f"{student}\n")
    
    print(f"📝 Danh sách classes: {class_names_file}")
    
    print("\n💡 Bước tiếp theo:")
    print("   Chạy: python train_model.py")
    print()


if __name__ == "__main__":
    prepare_training_data()
