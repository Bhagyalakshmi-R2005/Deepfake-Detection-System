# ======================================================
# audio_fake_detection.py (Final & Efficient Version)
# ======================================================
import os
import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import warnings
warnings.filterwarnings("ignore")

# ------------------ CONFIGURATION ------------------
MODEL_PATH = r"D:\AppaAmma1216\models\random_forest_model.joblib"
# ---------------------------------------------------

def extract_features(file_path):
    """
    Extract MFCC features from an audio file.
    MFCC = Mel-Frequency Cepstral Coefficients
    These represent the unique signature of sound,
    commonly used in speech and audio analysis.
    """
    try:
        # Load audio file (resampled automatically)
        audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')

        # Extract 40 MFCC coefficients (frequency features)
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)

        # Take the mean of each coefficient across time frames → (40 features)
        mfccs_processed = np.mean(mfccs.T, axis=0)

        return mfccs_processed

    except Exception as e:
        print(f"⚠️ Error while processing {file_path}: {e}")
        return None

def runtest(example_file_path):
    """
    Predict whether a given audio file is Real or Fake.
    Loads the trained Random Forest model and performs inference.
    """
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        return "Model file missing."

    # Load pre-trained model
    loaded_model = joblib.load(MODEL_PATH)

    # Extract features from the input audio
    example_features = extract_features(example_file_path)
    if example_features is None:
        return "❌ Error: Could not extract features from the given audio file."

    # Predict using Random Forest
    prediction = loaded_model.predict([example_features])

    # Map numerical label → class name
    class_label = "Real" if prediction[0] == 1 else "Fake"

    return f"🎧 Prediction: {class_label} Audio File"

def main():
    """Main function for testing an example audio file."""
    # ✅ Update this path with your sample audio
    example_file_path = r"D:\AppaAmma1216\processed\sample_data\audio\fake\fake (2).wav"

    if not os.path.exists(example_file_path):
        print(f"❌ Audio file not found: {example_file_path}")
        return

    print("🔍 Analyzing audio file for Deepfake detection...\n")
    result = runtest(example_file_path)
    print(result)

if __name__ == "__main__":
    main()
