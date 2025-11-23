"""
Script kiểm tra và chuẩn hóa dataset
Phát hiện các vấn đề về dataset và đưa ra khuyến nghị
"""
import os
from PIL import Image
import numpy as np
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAPTURED_FACES_DIR = os.path.join(BASE_DIR, "captured_faces")

def analyze_dataset():
    """Phân tích và kiểm tra dataset"""
    print("\n" + "="*70)
    print("🔍 PHÂN TÍCH DATASET")
    print("="*70)
    
    if not os.path.exists(CAPTURED_FACES_DIR):
        print("❌ Không tìm thấy thư mục captured_faces!")
        return
    
    students = [d for d in os.listdir(CAPTURED_FACES_DIR) 
                if os.path.isdir(os.path.join(CAPTURED_FACES_DIR, d))]
    
    if not students:
        print("❌ Không có dữ liệu sinh viên!")
        return
    
    print(f"\n📊 Tìm thấy {len(students)} sinh viên:\n")
    
    total_images = 0
    student_data = {}
    sizes_all = []
    
    for student in students:
        folder_path = os.path.join(CAPTURED_FACES_DIR, student)
        images = [f for f in os.listdir(folder_path) 
                 if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        count = len(images)
        total_images += count
        
        # Kiểm tra kích thước ảnh
        sizes = []
        for img_name in images[:10]:  # Kiểm tra 10 ảnh đầu
            try:
                img_path = os.path.join(folder_path, img_name)
                img = Image.open(img_path)
                sizes.append(img.size)
                sizes_all.append(img.size)
            except:
                pass
        
        student_data[student] = {
            'count': count,
            'sizes': sizes
        }
        
        # Hiển thị
        status = "✅" if count >= 50 else "⚠️" if count >= 30 else "❌"
        print(f"{status} {student:<30} {count:>4} ảnh")
    
    print(f"\n📈 Tổng cộng: {total_images} ảnh")
    
    # Phân tích độ cân bằng
    print("\n" + "="*70)
    print("⚖️  PHÂN TÍCH ĐỘ CÂN BẰNG DATASET")
    print("="*70)
    
    counts = [data['count'] for data in student_data.values()]
    max_count = max(counts)
    min_count = min(counts)
    avg_count = sum(counts) / len(counts)
    
    print(f"\n📊 Thống kê:")
    print(f"  • Nhiều nhất: {max_count} ảnh")
    print(f"  • Ít nhất: {min_count} ảnh")
    print(f"  • Trung bình: {avg_count:.1f} ảnh")
    print(f"  • Chênh lệch: {max_count - min_count} ảnh")
    
    imbalance_ratio = max_count / min_count if min_count > 0 else 0
    
    if imbalance_ratio > 2.0:
        print(f"\n❌ Dataset KHÔNG CÂN BẰNG!")
        print(f"   Tỷ lệ: {imbalance_ratio:.1f}x (>{2}x là nguy hiểm)")
        print(f"   → Model sẽ thiên vị về class có nhiều ảnh!")
    elif imbalance_ratio > 1.5:
        print(f"\n⚠️  Dataset HƠI MẤT CÂN BẰNG")
        print(f"   Tỷ lệ: {imbalance_ratio:.1f}x")
        print(f"   → Nên cân bằng để model chính xác hơn")
    else:
        print(f"\n✅ Dataset CÂN BẰNG TỐT")
        print(f"   Tỷ lệ: {imbalance_ratio:.1f}x")
    
    # Phân tích kích thước ảnh
    print("\n" + "="*70)
    print("📐 PHÂN TÍCH KÍCH THƯỚC ẢNH")
    print("="*70)
    
    size_counter = Counter(sizes_all)
    print(f"\nCác kích thước phát hiện:")
    for size, count in size_counter.most_common():
        print(f"  • {size[0]}x{size[1]}: {count} ảnh")
    
    if len(size_counter) > 1:
        print(f"\n⚠️  Phát hiện NHIỀU KÍCH THƯỚC KHÁC NHAU!")
        print(f"   → Cần resize về kích thước chuẩn (112x112)")
    else:
        print(f"\n✅ Tất cả ảnh có cùng kích thước")
    
    # Khuyến nghị
    print("\n" + "="*70)
    print("💡 KHUYẾN NGHỊ")
    print("="*70)
    
    issues = []
    
    # Check số lượng ảnh
    for student, data in student_data.items():
        if data['count'] < 30:
            issues.append(f"❌ {student}: Quá ít ảnh ({data['count']}) - Cần >= 50 ảnh")
        elif data['count'] < 50:
            issues.append(f"⚠️  {student}: Số ảnh thấp ({data['count']}) - Nên có >= 50 ảnh")
    
    # Check cân bằng
    if imbalance_ratio > 1.5:
        issues.append(f"⚠️  Dataset mất cân bằng (tỷ lệ {imbalance_ratio:.1f}x)")
        issues.append(f"   → Chạy: python balance_dataset.py")
    
    # Check kích thước
    if len(size_counter) > 1:
        issues.append(f"⚠️  Ảnh có nhiều kích thước khác nhau")
        issues.append(f"   → Chạy: python prepare_training_data.py")
    
    if not issues:
        print("\n✅ Dataset đạt chuẩn! Có thể train model.")
    else:
        print("\nCác vấn đề cần sửa:\n")
        for issue in issues:
            print(f"  {issue}")
        
        print("\n🔧 Hành động khuyến nghị:")
        print("  1. Chạy: python balance_dataset.py  (Cân bằng dataset)")
        print("  2. Chạy: python prepare_training_data.py  (Chuẩn hóa + augment)")
        print("  3. Chạy: python train_model.py  (Train lại model)")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    analyze_dataset()
