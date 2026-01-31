# ==========================================
# src/test_single_image.py (Final Stable Version)
# ==========================================
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.models import load_model

# Try importing FixedDropout (EfficientNet custom layer)
try:
    from efficientnet.keras import FixedDropout
except ImportError:
    try:
        from efficientnet.tfkeras import FixedDropout
    except ImportError:
        FixedDropout = None  # fallback if not found

# Hide TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# --- Configuration ---
MODEL_PATH = r"D:\AppaAmma1216\models\best_model.h5"
IMG_SIZE = 128   # ✅ Match model's expected input size
THRESHOLD = 0.5  # threshold for classification

# --- Predict Function ---
def predict_image(model, img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    pred = model.predict(img_array, verbose=0)[0][0]
    label = "FAKE" if pred >= THRESHOLD else "REAL"

    print(f"\n🖼️ Image: {os.path.basename(img_path)}")
    print(f"   → Prediction: {label}")
    print(f"   → Confidence: {pred:.4f}")

# --- Main Function ---
def main():
    print("📦 Loading model...")
    custom_objects = {'FixedDropout': FixedDropout} if FixedDropout else {}
    model = load_model(MODEL_PATH, custom_objects=custom_objects)
    print("✅ Model loaded successfully!")

    test_images = [
        r"D:\AppaAmma1216\processed\sample_data\image\real\real1.jpg",
        r"D:\AppaAmma1216\processed\sample_data\image\fake\fake1.jpg"
    ]

    print("\n🔍 Starting predictions on test images...")
    for img_path in test_images:
        if os.path.exists(img_path):
            predict_image(model, img_path)
        else:
            print(f"⚠️ File not found: {img_path}")

    print("\n✅ Testing completed successfully!")

# --- Entry Point ---
if __name__ == "__main__":
    main()
