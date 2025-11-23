
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(BASE_DIR, "processed_dataset")
MODEL_DIR = os.path.join(BASE_DIR, "model")
IMG_SIZE = (112, 112)
BATCH_SIZE = 16  # Giảm batch size
EPOCHS = 30  # Giảm epochs

def create_simple_model(num_classes):
    """Model đơn giản hơn cho dataset nhỏ"""
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', input_shape=(112, 112, 3)),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        # Block 2
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        # Block 3
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        # Dense layers
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    return model


def train_simple():
    """Training với model đơn giản"""
    print("\n" + "="*70)
    print("🎓 TRAINING MODEL ĐƠN GIẢN (Cho dataset nhỏ)")
    print("="*70)
    
    train_dir = os.path.join(PROCESSED_DIR, "train")
    val_dir = os.path.join(PROCESSED_DIR, "val")
    
    if not os.path.exists(train_dir):
        print("❌ Không tìm thấy dữ liệu training!")
        return
    
    class_names = [d for d in os.listdir(train_dir) 
                   if os.path.isdir(os.path.join(train_dir, d))]
    num_classes = len(class_names)
    
    print(f"\n📊 Thông tin:")
    print(f"   • Số classes: {num_classes}")
    print(f"   • Image size: {IMG_SIZE}")
    print(f"   • Batch size: {BATCH_SIZE}")
    print(f"   • Epochs: {EPOCHS}")
    print(f"   • Model: Simple CNN")
    
    # Strong augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.3,
        height_shift_range=0.3,
        shear_range=0.3,
        zoom_range=0.3,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        fill_mode='nearest'
    )
    
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    print("\n📂 Loading dữ liệu...")
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )
    
    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    print(f"\n✔ Training samples: {train_generator.samples}")
    print(f"✔ Validation samples: {val_generator.samples}")
    
    # Model
    print("\n🏗️  Xây dựng model đơn giản...")
    model = create_simple_model(num_classes)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),  # LR thấp hơn
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\n📋 Model summary:")
    model.summary()
    
    # Callbacks
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    best_model_path = os.path.join(MODEL_DIR, "facemodel_best.keras")
    
    callbacks = [
        ModelCheckpoint(
            best_model_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=8,
            restore_best_weights=True,
            verbose=1
        )
    ]
    
    # Training
    print("\n🚀 Bắt đầu training...\n")
    print("="*70)
    
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Lưu model
    main_model_path = os.path.join(MODEL_DIR, "facemodel1.keras")
    model.save(main_model_path)
    
    print("\n" + "="*70)
    print("✅ HOÀN TẤT TRAINING!")
    print("="*70)
    
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    
    print(f"\n📊 Kết quả:")
    print(f"   • Training accuracy: {final_train_acc:.4f}")
    print(f"   • Validation accuracy: {final_val_acc:.4f}")
    
    print(f"\n💾 Model đã lưu: {main_model_path}")
    
    # Vẽ biểu đồ
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train')
    plt.plot(history.history['val_accuracy'], label='Validation')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train')
    plt.plot(history.history['val_loss'], label='Validation')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    chart_path = os.path.join(MODEL_DIR, f"training_simple_{timestamp}.png")
    plt.savefig(chart_path)
    print(f"✔ Biểu đồ: {chart_path}")
    
    print("\n💡 Bước tiếp theo:")
    print("   python test_model.py")
    print()
    
    if final_val_acc >= 0.7:
        print("🎉 Model đạt accuracy tốt (>70%)!")
    else:
        print("⚠️  Model vẫn chưa đạt 70%. Cần thêm dữ liệu!")


if __name__ == "__main__":
    train_simple()
