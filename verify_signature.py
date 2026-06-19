import cv2
import numpy as np
import joblib

# ================= LOAD MODELS =================
svm_model = joblib.load("svm_model.pkl")
knn_model = joblib.load("knn_model.pkl")
rf_model = joblib.load("rf_model.pkl")
scaler = joblib.load("scaler.pkl")

# ================= IMAGE PREPROCESS =================
def preprocess_image(img_path):
    img = cv2.imread(img_path, 0)  # grayscale

    if img is None:
        raise ValueError("Image not found or invalid path")

    img = cv2.resize(img, (100, 100))

    # flatten
    img = img.reshape(1, -1)

    # scale (VERY IMPORTANT)
    img = scaler.transform(img)

    return img

# ================= PREDICTION =================
def compare_signatures(img_path):

    img = preprocess_image(img_path)

    svm_pred = svm_model.predict(img)[0]
    knn_pred = knn_model.predict(img)[0]
    rf_pred = rf_model.predict(img)[0]

    # majority voting
    votes = [svm_pred, knn_pred, rf_pred]
    final_pred = int(round(sum(votes) / len(votes)))

    # ================= FIXED LOGIC =================
    if final_pred == 1:
        return "Forged Signature ❌"
    else:
        return "Genuine Signature ✅"

# ================= TEST =================
if __name__ == "__main__":
    path = "sample.jpg"   # change to your image name
    result = compare_signatures(path)
    print(result)