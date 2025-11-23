"""
Script xem thống kê và phân tích dữ liệu điểm danh
"""
import pandas as pd
import os
from datetime import datetime, timedelta
import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ATTENDANCE_FILE = os.path.join(BASE_DIR, "attendance.csv")


def load_attendance_data():
    """Đọc dữ liệu điểm danh"""
    if not os.path.exists(ATTENDANCE_FILE):
        return None
    
    try:
        df = pd.read_csv(ATTENDANCE_FILE, encoding="utf-8")
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
        return df
    except Exception as e:
        print(f"Lỗi đọc file: {e}")
        return None


def statistics_summary():
    """Hiển thị thống kê tổng quan"""
    df = load_attendance_data()
    
    if df is None or df.empty:
        print("❌ Chưa có dữ liệu điểm danh")
        return
    
    print("\n" + "="*60)
    print("📊 THỐNG KÊ TỔNG QUAN ĐIỂM DANH")
    print("="*60)
    
    # Tổng số lần điểm danh
    total_records = len(df)
    print(f"📝 Tổng số lần điểm danh: {total_records}")
    
    # Số sinh viên duy nhất
    unique_students = df['Name'].nunique()
    print(f"👥 Số sinh viên: {unique_students}")
    
    # Thống kê theo sinh viên
    print("\n📋 Thống kê theo sinh viên:")
    print("-" * 60)
    student_counts = df['Name'].value_counts()
    for name, count in student_counts.items():
        print(f"  • {name:<30} {count:>3} lần")
    
    # Thống kê theo ngày (nếu có cột Date)
    if 'Date' in df.columns:
        print("\n📅 Thống kê theo ngày:")
        print("-" * 60)
        date_counts = df['Date'].dt.date.value_counts().sort_index()
        for date, count in date_counts.items():
            print(f"  • {date}: {count} lượt")
        
        # Ngày có nhiều điểm danh nhất
        max_date = date_counts.idxmax()
        max_count = date_counts.max()
        print(f"\n🏆 Ngày có nhiều điểm danh nhất: {max_date} ({max_count} lượt)")
    
    # Top 3 sinh viên chăm chỉ nhất
    print("\n🌟 TOP 3 sinh viên chăm chỉ nhất:")
    print("-" * 60)
    top_students = student_counts.head(3)
    for idx, (name, count) in enumerate(top_students.items(), 1):
        medal = "🥇" if idx == 1 else "🥈" if idx == 2 else "🥉"
        print(f"  {medal} {name}: {count} lần")
    
    print("="*60 + "\n")


def attendance_by_date(date_str=None):
    """Xem điểm danh theo ngày cụ thể"""
    df = load_attendance_data()
    
    if df is None or df.empty:
        print("❌ Chưa có dữ liệu điểm danh")
        return
    
    if 'Date' not in df.columns:
        print("❌ Dữ liệu không có thông tin ngày")
        return
    
    if date_str is None:
        date_str = datetime.now().strftime("%Y-%m-%d")
    
    # Filter theo ngày
    df_date = df[df['Date'].dt.strftime("%Y-%m-%d") == date_str]
    
    print(f"\n📅 Điểm danh ngày {date_str}")
    print("="*60)
    
    if df_date.empty:
        print("❌ Không có dữ liệu điểm danh trong ngày này")
    else:
        print(f"📊 Tổng cộng: {len(df_date)} lượt\n")
        for idx, row in df_date.iterrows():
            print(f"  {row['Time']:<12} - {row['Name']}")
    
    print("="*60 + "\n")


def attendance_this_week():
    """Xem điểm danh tuần này"""
    df = load_attendance_data()
    
    if df is None or df.empty or 'Date' not in df.columns:
        print("❌ Chưa có dữ liệu điểm danh")
        return
    
    # Lấy ngày đầu tuần
    today = datetime.now()
    start_of_week = today - timedelta(days=today.weekday())
    
    df_week = df[df['Date'] >= start_of_week.date()]
    
    print("\n📅 ĐIỂM DANH TUẦN NÀY")
    print("="*60)
    print(f"📊 Tổng cộng: {len(df_week)} lượt\n")
    
    # Thống kê theo ngày
    date_counts = df_week.groupby(df_week['Date'].dt.date).size()
    
    for date, count in date_counts.items():
        print(f"{date}: {count} lượt")
    
    print("="*60 + "\n")


def show_statistics_gui():
    """Hiển thị thống kê bằng GUI"""
    df = load_attendance_data()
    
    if df is None or df.empty:
        messagebox.showerror("Lỗi", "Chưa có dữ liệu điểm danh!")
        return
    
    # Tạo cửa sổ
    window = tk.Tk()
    window.title("Thống kê điểm danh")
    window.geometry("900x700")
    window.configure(bg="#f5f5f5")
    
    # Header
    header = tk.Label(window, text="📊 THỐNG KÊ ĐIỂM DANH",
                     font=("Arial", 20, "bold"),
                     bg="#1976D2", fg="white", pady=15)
    header.pack(fill="x")
    
    # Notebook (tabs)
    notebook = ttk.Notebook(window)
    notebook.pack(fill="both", expand=True, padx=10, pady=10)
    
    # Tab 1: Tổng quan
    tab1 = tk.Frame(notebook, bg="#ffffff")
    notebook.add(tab1, text="Tổng quan")
    
    # Thống kê tổng quan
    total_records = len(df)
    unique_students = df['Name'].nunique()
    
    info_frame = tk.Frame(tab1, bg="#ffffff")
    info_frame.pack(pady=20)
    
    tk.Label(info_frame, text=f"📝 Tổng số lần điểm danh: {total_records}",
            font=("Arial", 14), bg="#ffffff").pack(pady=5)
    tk.Label(info_frame, text=f"👥 Số sinh viên: {unique_students}",
            font=("Arial", 14), bg="#ffffff").pack(pady=5)
    
    # Bảng thống kê theo sinh viên
    tk.Label(tab1, text="Thống kê theo sinh viên:",
            font=("Arial", 12, "bold"), bg="#ffffff").pack(pady=10)
    
    tree_frame = tk.Frame(tab1, bg="#ffffff")
    tree_frame.pack(fill="both", expand=True, padx=20, pady=10)
    
    columns = ("STT", "Tên sinh viên", "Số lần điểm danh")
    tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=15)
    
    for col in columns:
        tree.heading(col, text=col)
        tree.column(col, width=200, anchor="center")
    
    scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scrollbar.set)
    
    tree.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")
    
    # Điền dữ liệu
    student_counts = df['Name'].value_counts()
    for idx, (name, count) in enumerate(student_counts.items(), 1):
        tree.insert("", "end", values=(idx, name, count))
    
    # Tab 2: Biểu đồ (nếu có matplotlib)
    try:
        import matplotlib.pyplot as plt
        
        tab2 = tk.Frame(notebook, bg="#ffffff")
        notebook.add(tab2, text="Biểu đồ")
        
        fig = Figure(figsize=(8, 6), facecolor='white')
        ax = fig.add_subplot(111)
        
        # Biểu đồ cột
        student_counts = df['Name'].value_counts().head(10)
        ax.bar(range(len(student_counts)), student_counts.values, color='#1976D2')
        ax.set_xticks(range(len(student_counts)))
        ax.set_xticklabels(student_counts.index, rotation=45, ha='right')
        ax.set_ylabel('Số lần điểm danh')
        ax.set_title('Top 10 sinh viên có số lần điểm danh nhiều nhất')
        ax.grid(axis='y', alpha=0.3)
        
        fig.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, tab2)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
    except ImportError:
        pass
    
    window.mainloop()


def main():
    """Menu chính"""
    while True:
        print("\n" + "="*60)
        print("📊 XEM THỐNG KÊ ĐIỂM DANH")
        print("="*60)
        print("1. Thống kê tổng quan")
        print("2. Xem điểm danh hôm nay")
        print("3. Xem điểm danh tuần này")
        print("4. Xem điểm danh theo ngày cụ thể")
        print("5. Hiển thị GUI thống kê")
        print("0. Thoát")
        print("="*60)
        
        choice = input("\nChọn chức năng (0-5): ").strip()
        
        if choice == "1":
            statistics_summary()
        elif choice == "2":
            attendance_by_date()
        elif choice == "3":
            attendance_this_week()
        elif choice == "4":
            date = input("Nhập ngày (YYYY-MM-DD): ").strip()
            attendance_by_date(date)
        elif choice == "5":
            show_statistics_gui()
        elif choice == "0":
            print("👋 Tạm biệt!")
            break
        else:
            print("❌ Lựa chọn không hợp lệ!")


if __name__ == "__main__":
    main()
