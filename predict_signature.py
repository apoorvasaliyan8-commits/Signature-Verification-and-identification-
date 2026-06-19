import os
import cv2
import numpy as np
import joblib

# ================= CREATE MODELS FOLDER =================

if not os.path.exists("models"):
    os.makedirs("models")

# ================= LOAD MODELS =================

try:

    svm_model = joblib.load("models/svm_model.pkl")
    knn_model = joblib.load("models/knn_model.pkl")
    rf_model = joblib.load("models/rf_model.pkl")

    scaler = joblib.load("models/scaler.pkl")

    print("All Models Loaded Successfully ✅")

    print("\n========== MODEL INFO ==========")

    print("SVM Features Expected :", svm_model.n_features_in_)
    print("KNN Features Expected :", knn_model.n_features_in_)
    print("RF Features Expected  :", rf_model.n_features_in_)
    print("Scaler Features       :", scaler.n_features_in_)

except Exception as e:

    print("Model Loading Failed ❌")
    print(e)

# =========================================================
# ================= PREDICTION FUNCTION ===================
# =========================================================

def predict_signature(path):

    # ================= READ IMAGE =================

    img = cv2.imread(path, 0)

    if img is None:
        return "Invalid Image ❌", "0%", "Unknown"

    # ================= PREPROCESSING =================

    img = cv2.resize(img, (50, 50))

    _, img = cv2.threshold(
        img,
        127,
        255,
        cv2.THRESH_BINARY
    )

    img = img / 255.0

    img = img.flatten().reshape(1, -1)

    print("\n========== IMAGE INFO ==========")
    print("Image Shape After Flatten :", img.shape)
    print("Total Features            :", img.shape[1])

    try:

        img = scaler.transform(img)

    except Exception as e:

        print("\nSCALER ERROR ❌")
        print(e)

        return "Feature Mismatch", "0%", "Unknown"

    # ================= MODEL PREDICTIONS =================

    try:

        svm_prediction = svm_model.predict(img)[0]
        knn_prediction = knn_model.predict(img)[0]
        rf_prediction = rf_model.predict(img)[0]

    except Exception as e:

        print("\nMODEL ERROR ❌")
        print(e)

        return "Feature Mismatch", "0%", "Unknown"

    print("\n========== MODEL OUTPUTS ==========")

    print("SVM Prediction :", svm_prediction)
    print("KNN Prediction :", knn_prediction)
    print("RF Prediction  :", rf_prediction)

    # ================= MAJORITY VOTING =================

    predictions = [
        svm_prediction,
        knn_prediction,
        rf_prediction
    ]

    final_prediction = max(
        set(predictions),
        key=predictions.count
    )

    print("Final Prediction :", final_prediction)

    # ================= PROBABILITY =================

    try:

        svm_prob = svm_model.predict_proba(img)[0]

        genuine_prob = round(svm_prob[0] * 100, 2)
        forged_prob = round(svm_prob[1] * 100, 2)

    except:

        genuine_prob = 50
        forged_prob = 50

    print("Genuine Probability :", genuine_prob, "%")
    print("Forged Probability  :", forged_prob, "%")

    # ================= FINAL RESULT =================

    if final_prediction == 0:

        result = "Genuine"
        confidence = str(genuine_prob) + "%"

    else:

        result = "Forged"
        confidence = str(forged_prob) + "%"

    return result, confidence, "SVM + KNN + RF"


# =========================================================
# ======================= TEST ============================
# =========================================================

if __name__ == "__main__":

    sample_path = r"C:\Users\Apoorva\OneDrive\Desktop\signature_project\sample.jpg"

    result, confidence, model = predict_signature(sample_path)

    print("\n========== FINAL OUTPUT ==========")

    print("Result     :", result)
    print("Confidence :", confidence)
    print("Model      :", model)

    print("\nPrediction Completed Successfully 🚀")