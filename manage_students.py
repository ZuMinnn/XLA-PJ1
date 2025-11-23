"""
Script quản lý sinh viên - Thêm sinh viên mới vào hệ thống
"""
import os
import cv2
from mtcnn import MTCNN
import tkinter as tk
from tkinter import simpledialog, messagebox

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAPTURED_FACES_DIR = os.path.join(BASE_DIR, "captured_faces")
IMG_SIZE = (112, 112)

detector = MTCNN()


def add_student_from_webcam():
    """Thêm sinh viên mới bằng cách chụp qua webcam"""
    
    # Tạo tkinter root để nhập tên
    root = tk.Tk()
    root.withdraw()
    
    student_name = simpledialog.askstring(
        "Thêm sinh viên", 
        "Nhập tên sinh viên (VD: Nguyen_Van_A):"
    )
    
    if not student_name:
        messagebox.showwarning("Cảnh báo", "Bạn chưa nhập tên!")
        return
    
    # Tạo folder
    save_dir = os.path.join(CAPTURED_FACES_DIR, student_name)
    os.makedirs(save_dir, exist_ok=True)
    
    root.destroy()
    
    # Bắt đầu chụp
    cam = cv2.VideoCapture(0)
    
    print(f"\n📸 Bắt đầu thu thập ảnh cho: {student_name}")
    print("📌 Webcam sẽ tự động chụp khi phát hiện mặt")
    print("🎯 Mục tiêu: 50-100 ảnh")
    print("❌ Nhấn Q để kết thúc\n")
    
    img_count = 0
    target_images = 100
    
    while img_count < target_images:
        ret, frame = cam.read()
        if not ret:
            print("❌ Không đọc được webcam")
            break
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = detector.detect_faces(rgb_frame)
        
        # Hiển thị số ảnh đã chụp
        text = f"Da chup: {img_count}/{target_images}"
        cv2.putText(frame, text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        for face in faces:
            x, y, w, h = face['box']
            x, y = max(0, x), max(0, y)
            
            cropped = frame[y:y+h, x:x+w]
            
            if cropped.size == 0:
                continue
            
            # Resize và lưu
            cropped = cv2.resize(cropped, IMG_SIZE)
            img_path = os.path.join(save_dir, f"{student_name}_{img_count}.jpg")
            cv2.imwrite(img_path, cropped)
            img_count += 1
            
            print(f"✔ Đã lưu ảnh {img_count}/{target_images}")
            
            # Vẽ bounding box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        cv2.imshow(f"Thu thap anh - {student_name}", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cam.release()
    cv2.destroyAllWindows()
    
    print(f"\n🎉 Hoàn tất! Đã thu thập {img_count} ảnh")
    print(f"📁 Ảnh được lưu tại: {save_dir}")
    print("\n⚠ LƯU Ý: Bạn cần train lại model để nhận diện sinh viên mới!")


def list_students():
    """Liệt kê tất cả sinh viên trong hệ thống"""
    if not os.path.exists(CAPTURED_FACES_DIR):
        print("❌ Chưa có dữ liệu sinh viên")
        return
    
    students = [d for d in os.listdir(CAPTURED_FACES_DIR) 
                if os.path.isdir(os.path.join(CAPTURED_FACES_DIR, d))]
    
    print("\n📋 Danh sách sinh viên trong hệ thống:")
    print("=" * 50)
    
    for idx, student in enumerate(students, 1):
        folder_path = os.path.join(CAPTURED_FACES_DIR, student)
        img_count = len([f for f in os.listdir(folder_path) 
                        if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        print(f"{idx}. {student:<30} ({img_count} ảnh)")
    
    print("=" * 50)
    print(f"📊 Tổng cộng: {len(students)} sinh viên\n")


def delete_student():
    """Xóa sinh viên khỏi hệ thống"""
    list_students()
    
    if not os.path.exists(CAPTURED_FACES_DIR):
        return
    
    root = tk.Tk()
    root.withdraw()
    
    student_name = simpledialog.askstring(
        "Xóa sinh viên", 
        "Nhập tên sinh viên muốn xóa:"
    )
    
    if not student_name:
        return
    
    student_path = os.path.join(CAPTURED_FACES_DIR, student_name)
    
    if not os.path.exists(student_path):
        messagebox.showerror("Lỗi", f"Không tìm thấy sinh viên: {student_name}")
        return
    
    confirm = messagebox.askyesno(
        "Xác nhận", 
        f"Bạn có chắc muốn xóa sinh viên: {student_name}?"
    )
    
    if confirm:
        import shutil
        shutil.rmtree(student_path)
        messagebox.showinfo("Thành công", f"Đã xóa sinh viên: {student_name}")
        print(f"✔ Đã xóa: {student_name}")
        print("⚠ LƯU Ý: Bạn nên train lại model!")
    
    root.destroy()


def main():
    """Menu chính"""
    while True:
        print("\n" + "="*50)
        print("🎓 QUẢN LÝ SINH VIÊN - HỆ THỐNG ĐIỂM DANH")
        print("="*50)
        print("1. Thêm sinh viên mới (chụp webcam)")
        print("2. Xem danh sách sinh viên")
        print("3. Xóa sinh viên")
        print("0. Thoát")
        print("="*50)
        
        choice = input("\nChọn chức năng (0-3): ").strip()
        
        if choice == "1":
            add_student_from_webcam()
        elif choice == "2":
            list_students()
        elif choice == "3":
            delete_student()
        elif choice == "0":
            print("👋 Tạm biệt!")
            break
        else:
            print("❌ Lựa chọn không hợp lệ!")


if __name__ == "__main__":
    main()
