# ================================================
# video_face_detection.py (Final + Video Summary)
# ================================================
import cv2
import numpy as np
from mtcnn import MTCNN
from tensorflow.keras.models import load_model
from efficientnet.tfkeras import preprocess_input
import os

# ------------------ CONFIGURATION ------------------
MODEL_PATH = r"D:\AppaAmma1216\models\best_model.h5"
VIDEO_PATH = r"D:\AppaAmma1216\processed\sample_data\videos\real\real2.mp4"
OUTPUT_PATH = r"D:\AppaAmma1216\processed\sample_data\videos\output_result.avi"
INPUT_SIZE = 128
FACE_CONF_THRESHOLD = 0.95
PRED_THRESHOLD = 0.5
DISPLAY = True
# ---------------------------------------------------

print("📦 Loading model...")
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

detector = MTCNN()

def preprocess_image(img):
    img = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE))
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    return img

def predict_face(face_img):
    processed_img = preprocess_image(face_img)
    pred = model.predict(processed_img, verbose=0)[0][0]
    label = "FAKE" if pred >= PRED_THRESHOLD else "REAL"
    confidence = pred if label == "FAKE" else (1 - pred)
    return label, confidence

def process_video(video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Error: Could not open video.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print("🎥 Processing video... Press 'q' to stop early.")
    frame_count = 0
    total_real, total_fake = 0, 0
    total_confidence = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        faces = detector.detect_faces(frame)

        for face in faces:
            confidence = face['confidence']
            if confidence < FACE_CONF_THRESHOLD:
                continue

            x, y, w, h = face['box']
            x, y = max(0, x), max(0, y)
            face_crop = frame[y:y+h, x:x+w]

            if face_crop.size == 0:
                continue

            label, conf = predict_face(face_crop)
            color = (0, 255, 0) if label == "REAL" else (0, 0, 255)
            label_text = f"{label} ({conf * 100:.1f}%)"

            # Draw bounding box and label
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label_text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Keep track of predictions
            if label == "FAKE":
                total_fake += 1
                total_confidence += conf
            else:
                total_real += 1
                total_confidence += conf

        out.write(frame)

        if DISPLAY:
            cv2.imshow('DeepFake Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("🛑 Interrupted by user.")
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # Compute overall video result
    total_predictions = total_real + total_fake
    avg_confidence = (total_confidence / total_predictions) * 100 if total_predictions > 0 else 0
    fake_ratio = (total_fake / total_predictions) * 100 if total_predictions > 0 else 0

    if fake_ratio > 50:
        overall_label = "FAKE"
    else:
        overall_label = "REAL"

    print(f"\n✅ Video processing complete. Saved to: {output_path}")
    print(f"📊 Total frames processed: {frame_count}")
    print(f"🧾 Total Predictions: {total_predictions}")
    print(f"🟢 Real Faces: {total_real} | 🔴 Fake Faces: {total_fake}")
    print(f"🎯 Average Confidence: {avg_confidence:.2f}%")
    print(f"\n🧠 Final Video Verdict: {overall_label} ({fake_ratio:.2f}% Fake Content)\n")

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        return
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ Video not found: {VIDEO_PATH}")
        return

    process_video(VIDEO_PATH, OUTPUT_PATH)

if __name__ == "__main__":
    main()
