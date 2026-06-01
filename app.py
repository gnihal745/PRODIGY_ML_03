from flask import Flask, render_template, request
import cv2
import numpy as np
import joblib
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

os.makedirs("uploads", exist_ok=True)
os.makedirs("static", exist_ok=True)

model = joblib.load("catdog_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    filename = secure_filename(file.filename)

    upload_path = os.path.join("uploads", filename)
    static_path = os.path.join("static", filename)

    file.save(upload_path)

    import shutil
    shutil.copy(upload_path, static_path)

    img = cv2.imread(upload_path)

    img = cv2.resize(img, (64, 64))
    img = img.flatten().reshape(1, -1)

    prediction = model.predict(img)

    result = "🐱 Cat" if prediction[0] == 0 else "🐶 Dog"

    return render_template(
        "index.html",
        prediction=result,
        image=filename
    )

if __name__ == "__main__":
    app.run(debug=True)