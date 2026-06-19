import os
import cv2
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# =====================================================
# CREATE MODELS FOLDER
# =====================================================

os.makedirs("models", exist_ok=True)

# =====================================================
# DATASET PATH
# =====================================================

dataset_path = "dataset"

classes = ["genuine", "forged"]

X = []
y = []

# =====================================================
# LOAD IMAGES
# =====================================================

for label, folder in enumerate(classes):

    path = os.path.join(dataset_path, folder)

    if not os.path.exists(path):
        print("Folder Not Found:", path)
        continue

    for img_name in os.listdir(path):

        img_path = os.path.join(path, img_name)

        img = cv2.imread(img_path, 0)

        if img is None:
            continue

        # Resize (50x50 = 2500 features)
        img = cv2.resize(img, (50, 50))

        # Binary Threshold
        _, img = cv2.threshold(
            img,
            127,
            255,
            cv2.THRESH_BINARY
        )

        # Normalize
        img = img / 255.0

        # Flatten
        img = img.flatten()

        X.append(img)
        y.append(label)

# =====================================================
# CONVERT TO NUMPY
# =====================================================

X = np.array(X)
y = np.array(y)

print("\n========== DATASET INFO ==========")
print("Total Images :", len(X))
print("Dataset Shape :", X.shape)

if len(X) > 0:
    print("Features Per Image :", X.shape[1])

print("Labels :", np.unique(y, return_counts=True))

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Features :", X_train.shape[1])

# =====================================================
# SCALER
# =====================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "models/scaler.pkl")

print("Scaler Saved ✅")
print("Scaler Features :", scaler.n_features_in_)

# =====================================================
# SVM
# =====================================================

print("\nTraining SVM...")

svm_model = SVC(
    kernel="linear",
    probability=True
)

svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_test)

svm_acc = accuracy_score(y_test, svm_pred)

joblib.dump(svm_model, "models/svm_model.pkl")

print("SVM Accuracy :", svm_acc)
print("SVM Expected Features :", svm_model.n_features_in_)

# =====================================================
# KNN
# =====================================================

print("\nTraining KNN...")

knn_model = KNeighborsClassifier(
    n_neighbors=3
)

knn_model.fit(X_train, y_train)

knn_pred = knn_model.predict(X_test)

knn_acc = accuracy_score(y_test, knn_pred)

joblib.dump(knn_model, "models/knn_model.pkl")

print("KNN Accuracy :", knn_acc)
print("KNN Expected Features :", knn_model.n_features_in_)

# =====================================================
# RANDOM FOREST
# =====================================================

print("\nTraining Random Forest...")

rf_model = RandomForestClassifier(
    n_estimators=50,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)

joblib.dump(rf_model, "models/rf_model.pkl")

print("RF Accuracy :", rf_acc)
print("RF Expected Features :", rf_model.n_features_in_)

# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n========== FINAL RESULTS ==========")

print("SVM Accuracy           :", round(svm_acc * 100, 2), "%")
print("KNN Accuracy           :", round(knn_acc * 100, 2), "%")
print("Random Forest Accuracy :", round(rf_acc * 100, 2), "%")

print("\nModels Saved Successfully ✅")

print("\nLABEL MAPPING")
print("0 = Genuine")
print("1 = Forged")

print("\n========== FEATURE CHECK ==========")
print("Expected Feature Count : 2500")
print("Image Size Used        : 50 x 50")
print("Training Completed Successfully 🚀")