import os
import cv2
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from keras.models import Sequential, load_model
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.utils import to_categorical

# ================= LOAD DATA =================
data = []
labels = []

dataset_path = "static/dataset"

for label, folder in [(1, 'genuine'), (0, 'forged')]:

    path = os.path.join(dataset_path, folder)

    if not os.path.exists(path):
        print(f"Folder not found: {path}")
        continue

    for img_name in os.listdir(path):

        img_path = os.path.join(path, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        img = cv2.resize(img, (100, 100))

        data.append(img)
        labels.append(label)

# ================= CHECK DATA =================
if len(data) == 0:
    raise Exception("No images found. Check dataset folder structure.")

# ================= CONVERT =================
data = np.array(data, dtype="float32")
data = data.reshape(-1, 100, 100, 1)
data = data / 255.0

labels = to_categorical(labels, num_classes=2)

# ================= SPLIT =================
X_train, X_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42
)

# ================= MODEL =================
model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', input_shape=(100,100,1)))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dense(2, activation='softmax'))

# ================= COMPILE =================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ================= TRAIN =================
model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# ================= SAVE =================
model.save("cnn_model.h5")

print("CNN Model Trained & Saved Successfully ✅")