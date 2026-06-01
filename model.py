import os
import cv2
import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

images = []
labels = []

cat_folder = "train/Cat"
dog_folder = "train/Dog"

print("Loading Cat Images...")

for file in os.listdir(cat_folder)[:500]:
    path = os.path.join(cat_folder, file)

    img = cv2.imread(path)

    if img is None:
        continue

    img = cv2.resize(img, (64, 64))
    images.append(img.flatten())
    labels.append(0)

print("Loading Dog Images...")

for file in os.listdir(dog_folder)[:500]:
    path = os.path.join(dog_folder, file)

    img = cv2.imread(path)

    if img is None:
        continue

    img = cv2.resize(img, (64, 64))
    images.append(img.flatten())
    labels.append(1)

print("Images Loaded:", len(images))

X = np.array(images)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training SVM...")

model = SVC(kernel="linear")
model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

print("Accuracy:", round(accuracy * 100, 2), "%")

joblib.dump(model, "catdog_model.pkl")

print("Model Saved Successfully!")