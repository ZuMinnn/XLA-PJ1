import cv2
import tkinter as tk
from tkinter import *
from tkinter import messagebox, ttk, filedialog
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import os
import datetime
from mtcnn import MTCNN
import pandas as pd

# ==============================
#  Cấu hình
# ==============================
# Sử dụng đường dẫn tương đối
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "facemodel1.keras")
ATTENDANCE_FILE = os.path.join(BASE_DIR, "attendance.csv")
CAPTURED_FACES_DIR = os.path.join(BASE_DIR, "captured_faces")

IMG_SIZE = (112, 112)
CONFIDENCE_THRESHOLD = 0.7  # Ngưỡng confidence tối thiểu
COOLDOWN_SECONDS = 300  # 5 phút cooldown để tránh điểm danh trùng

# Tự động load danh sách sinh viên từ thư mục captured_faces
if os.path.exists(CAPTURED_FACES_DIR):
    CLASS_NAMES = [d for d in os.listdir(CAPTURED_FACES_DIR) 
                   if os.path.isdir(os.path.join(CAPTURED_FACES_DIR, d))]
else:
    CLASS_NAMES = ["Akshay_Kumar", "Tran_Minh_Vu", "Brad_Pitt"]

detector = MTCNN()
model = tf.keras.models.load_model(MODEL_PATH)

# Nếu chưa có file thì tạo header
if not os.path.exists(ATTENDANCE_FILE):
    with open(ATTENDANCE_FILE, "w", encoding="utf-8") as f:
        f.write("Name,Date,Time\n")

# Track người đã điểm danh với timestamp
marked = {}  # {name: timestamp}
attendance_today = []  # Danh sách điểm danh hôm nay


# ==========================================
# Hàm dự đoán tên sinh viên từ frame webcam
# ==========================================
def predict_face(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(rgb)

    if len(faces) == 0:
        return None, 0, frame

    x, y, w, h = faces[0]['box']
    x, y = max(0, x), max(0, y)
    crop = frame[y:y+h, x:x+w]

    if crop.size == 0:
        return None, 0, frame

    crop = cv2.resize(crop, IMG_SIZE)
    crop = crop.astype("float32") / 255.0
    crop = np.expand_dims(crop, axis=0)

    pred = model.predict(crop, verbose=0)[0]
    idx = np.argmax(pred)
    name = CLASS_NAMES[idx]
    confidence = pred[idx]

    # Chỉ nhận diện nếu confidence >= threshold
    if confidence < CONFIDENCE_THRESHOLD:
        color = (0, 0, 255)  # Đỏ cho confidence thấp
        label = f"Unknown ({confidence:.2f})"
        name = None
    else:
        color = (0, 255, 0)  # Xanh cho confidence cao
        label = f"{name} ({confidence:.2f})"

    # Vẽ bounding box
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
    cv2.putText(frame, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return name, confidence, frame


# ==========================================
# Ghi điểm danh
# ==========================================
def mark_attendance(name):
    if name is None:
        return
    
    now = datetime.datetime.now()
    current_time = now.strftime("%H:%M:%S")
    current_date = now.strftime("%Y-%m-%d")
    
    # Kiểm tra cooldown
    if name in marked:
        last_marked = marked[name]
        elapsed = (now - last_marked).total_seconds()
        if elapsed < COOLDOWN_SECONDS:
            return
    
    # Ghi vào file
    with open(ATTENDANCE_FILE, "a", encoding="utf-8") as f:
        f.write(f"{name},{current_date},{current_time}\n")
    
    marked[name] = now
    attendance_today.append({
        "Name": name,
        "Date": current_date,
        "Time": current_time
    })
    
    # Cập nhật UI
    update_attendance_list()
    lbl_status.config(text=f"✔ Điểm danh thành công: {name} lúc {current_time}",
                      fg="#4CAF50")
    print(f"✔ Đã điểm danh: {name} lúc {current_time}")


# ==========================================
# Các hàm hỗ trợ GUI
# ==========================================
def update_attendance_list():
    """Cập nhật danh sách điểm danh trên UI"""
    for item in tree.get_children():
        tree.delete(item)
    
    for idx, record in enumerate(attendance_today, 1):
        tree.insert("", "end", values=(idx, record["Name"], record["Time"]))

def view_full_attendance():
    """Xem toàn bộ lịch sử điểm danh"""
    if not os.path.exists(ATTENDANCE_FILE):
        messagebox.showinfo("Thông báo", "Chưa có dữ liệu điểm danh!")
        return
    
    view_window = tk.Toplevel(root)
    view_window.title("Lịch sử điểm danh")
    view_window.geometry("700x500")
    view_window.configure(bg="#ffffff")
    
    # Treeview
    columns = ("STT", "Tên", "Ngày", "Giờ")
    tree_full = ttk.Treeview(view_window, columns=columns, show="headings", height=20)
    
    for col in columns:
        tree_full.heading(col, text=col)
        tree_full.column(col, width=150, anchor="center")
    
    # Scrollbar
    scrollbar = ttk.Scrollbar(view_window, orient="vertical", command=tree_full.yview)
    tree_full.configure(yscrollcommand=scrollbar.set)
    
    tree_full.pack(side="left", fill="both", expand=True, padx=10, pady=10)
    scrollbar.pack(side="right", fill="y", pady=10)
    
    # Load dữ liệu
    try:
        df = pd.read_csv(ATTENDANCE_FILE, encoding="utf-8")
        for idx, row in df.iterrows():
            tree_full.insert("", "end", values=(idx+1, row["Name"], row["Date"], row["Time"]))
    except Exception as e:
        messagebox.showerror("Lỗi", f"Không thể đọc file: {e}")

def export_to_excel():
    """Xuất báo cáo ra Excel"""
    if not os.path.exists(ATTENDANCE_FILE):
        messagebox.showinfo("Thông báo", "Chưa có dữ liệu điểm danh!")
        return
    
    try:
        save_path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
        )
        
        if save_path:
            df = pd.read_csv(ATTENDANCE_FILE, encoding="utf-8")
            df.to_excel(save_path, index=False)
            messagebox.showinfo("Thành công", f"Đã xuất báo cáo ra:\n{save_path}")
    except Exception as e:
        messagebox.showerror("Lỗi", f"Không thể xuất file: {e}")

def reset_attendance():
    """Reset danh sách điểm danh hôm nay"""
    global marked, attendance_today
    if messagebox.askyesno("Xác nhận", "Bạn có chắc muốn reset danh sách điểm danh?"):
        marked.clear()
        attendance_today.clear()
        update_attendance_list()
        lbl_status.config(text="Đã reset danh sách điểm danh", fg="#FF9800")

def start_camera():
    """Bắt đầu camera"""
    global is_running
    if not is_running:
        is_running = True
        btn_start.config(state="disabled")
        btn_stop.config(state="normal")
        lbl_status.config(text="Camera đang hoạt động...", fg="#2196F3")
        run_camera()

def stop_camera():
    """Dừng camera"""
    global is_running
    is_running = False
    btn_start.config(state="normal")
    btn_stop.config(state="disabled")
    lbl_status.config(text="Camera đã dừng", fg="#FF5722")

# ==========================================
# Hàm chạy webcam trong GUI
# ==========================================
is_running = False

def run_camera():
    if not is_running:
        return
    
    ret, frame = cap.read()
    if not ret:
        lbl_status.config(text="❌ Lỗi: Không đọc được webcam", fg="#E53935")
        return

    name, confidence, frame = predict_face(frame)
    
    # Cập nhật thông tin detection
    if name is not None:
        lbl_detection.config(
            text=f"Phát hiện: {name} (Độ tin cậy: {confidence:.2%})",
            fg="#4CAF50"
        )
        mark_attendance(name)
    else:
        lbl_detection.config(text="Đang quét...", fg="#757575")

    # Convert để hiển thị Tkinter
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    imgtk = ImageTk.PhotoImage(image=img)
    lbl_video.imgtk = imgtk
    lbl_video.configure(image=imgtk)

    lbl_video.after(10, run_camera)


# ==========================================
# GUI Tkinter - Giao diện nâng cao
# ==========================================
root = tk.Tk()
root.title("Hệ thống điểm danh bằng khuôn mặt")
root.geometry("1400x800")
root.configure(bg="#f5f5f5")

# Style configuration
style = ttk.Style()
style.theme_use("clam")
style.configure("Treeview", background="#ffffff", foreground="black", 
                rowheight=30, fieldbackground="#ffffff")
style.configure("Treeview.Heading", font=("Arial", 11, "bold"), 
                background="#2196F3", foreground="white")

# ===== HEADER =====
header_frame = Frame(root, bg="#1976D2", height=80)
header_frame.pack(fill="x")
header_frame.pack_propagate(False)

title = Label(header_frame, text="📷 HỆ THỐNG ĐIỂM DANH SINH VIÊN",
              font=("Arial", 26, "bold"),
              fg="white", bg="#1976D2")
title.pack(pady=20)

# ===== MAIN CONTAINER =====
main_container = Frame(root, bg="#f5f5f5")
main_container.pack(fill="both", expand=True, padx=20, pady=20)

# ===== LEFT PANEL - Video + Controls =====
left_panel = Frame(main_container, bg="#ffffff", relief="raised", bd=2)
left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))

# Video label
video_frame = Frame(left_panel, bg="#000000", width=640, height=480)
video_frame.pack(pady=20, padx=20)
video_frame.pack_propagate(False)

lbl_video = Label(video_frame, bg="#000000")
lbl_video.pack(fill="both", expand=True)

# Detection info
lbl_detection = Label(left_panel, text="Đang quét...",
                     font=("Arial", 14),
                     fg="#757575", bg="#ffffff")
lbl_detection.pack(pady=10)

# Control buttons
control_frame = Frame(left_panel, bg="#ffffff")
control_frame.pack(pady=20)

btn_start = Button(control_frame, text="▶ Bắt đầu",
                  font=("Arial", 14, "bold"),
                  bg="#4CAF50", fg="white",
                  width=12, height=2,
                  relief="flat",
                  cursor="hand2",
                  command=start_camera)
btn_start.grid(row=0, column=0, padx=10)

btn_stop = Button(control_frame, text="⏸ Dừng",
                 font=("Arial", 14, "bold"),
                 bg="#FF9800", fg="white",
                 width=12, height=2,
                 relief="flat",
                 cursor="hand2",
                 state="disabled",
                 command=stop_camera)
btn_stop.grid(row=0, column=1, padx=10)

btn_reset = Button(control_frame, text="🔄 Reset",
                  font=("Arial", 14, "bold"),
                  bg="#9C27B0", fg="white",
                  width=12, height=2,
                  relief="flat",
                  cursor="hand2",
                  command=reset_attendance)
btn_reset.grid(row=0, column=2, padx=10)

# Status label
lbl_status = Label(left_panel, text="Sẵn sàng để điểm danh",
                  font=("Arial", 12, "italic"),
                  fg="#2196F3", bg="#ffffff")
lbl_status.pack(pady=10)

# ===== RIGHT PANEL - Attendance List =====
right_panel = Frame(main_container, bg="#ffffff", relief="raised", bd=2, width=500)
right_panel.pack(side="right", fill="both", padx=(10, 0))
right_panel.pack_propagate(False)

# Title
attendance_title = Label(right_panel, text="📋 Danh sách điểm danh hôm nay",
                        font=("Arial", 16, "bold"),
                        fg="#1976D2", bg="#ffffff")
attendance_title.pack(pady=15)

# Treeview
tree_frame = Frame(right_panel, bg="#ffffff")
tree_frame.pack(fill="both", expand=True, padx=15, pady=10)

columns = ("STT", "Tên sinh viên", "Giờ")
tree = ttk.Treeview(tree_frame, columns=columns, show="headings", height=15)

tree.heading("STT", text="STT")
tree.heading("Tên sinh viên", text="Tên sinh viên")
tree.heading("Giờ", text="Giờ")

tree.column("STT", width=50, anchor="center")
tree.column("Tên sinh viên", width=200, anchor="center")
tree.column("Giờ", width=120, anchor="center")

# Scrollbar
scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
tree.configure(yscrollcommand=scrollbar.set)

tree.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

# Action buttons
action_frame = Frame(right_panel, bg="#ffffff")
action_frame.pack(pady=20)

btn_view = Button(action_frame, text="📊 Xem lịch sử",
                 font=("Arial", 12, "bold"),
                 bg="#2196F3", fg="white",
                 width=15,
                 relief="flat",
                 cursor="hand2",
                 command=view_full_attendance)
btn_view.grid(row=0, column=0, padx=5, pady=5)

btn_export = Button(action_frame, text="📤 Xuất Excel",
                   font=("Arial", 12, "bold"),
                   bg="#00BCD4", fg="white",
                   width=15,
                   relief="flat",
                   cursor="hand2",
                   command=export_to_excel)
btn_export.grid(row=0, column=1, padx=5, pady=5)

# ===== FOOTER =====
footer_frame = Frame(root, bg="#1976D2", height=50)
footer_frame.pack(side="bottom", fill="x")
footer_frame.pack_propagate(False)

footer_info = Label(footer_frame, 
                   text=f"📅 Ngày: {datetime.datetime.now().strftime('%d/%m/%Y')} | "
                        f"👤 Số sinh viên: {len(CLASS_NAMES)} | "
                        f"🎯 Ngưỡng tin cậy: {CONFIDENCE_THRESHOLD:.0%}",
                   font=("Arial", 10),
                   fg="white", bg="#1976D2")
footer_info.pack(pady=12)

btn_exit = Button(root, text="❌ Thoát",
                 font=("Arial", 12, "bold"),
                 bg="#E53935", fg="white",
                 width=12,
                 relief="flat",
                 cursor="hand2",
                 command=lambda: root.destroy())
btn_exit.place(relx=0.95, rely=0.95, anchor="se")

# ===== KHỞI TẠO CAMERA =====
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    messagebox.showerror("Lỗi", "Không thể mở camera!")
    root.destroy()

# ===== CHẠY ỨNG DỤNG =====
root.mainloop()

# ===== CLEANUP =====
cap.release()
cv2.destroyAllWindows()
