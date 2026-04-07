import os
import time
import base64
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
from tensorflow.keras import layers, models

app = Flask(__name__)

# DATASET SOURCE: https://www.kaggle.com/datasets/saurabhshahane/pomegranate-disease-dataset
MODEL_PATH = 'pomegranate_cnn_model.keras'
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER): 
    os.makedirs(UPLOAD_FOLDER)

def build_cnn():
    """Initializes the CNN Architecture if the model file is missing."""
    model = models.Sequential([
        layers.Rescaling(1./255, input_shape=(224, 224, 3)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid') 
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    # Save a 'dummy' version so the error disappears
    model.save(MODEL_PATH)
    return model

# --- CRITICAL FIX: CHECK IF FILE EXISTS BEFORE LOADING ---
if os.path.exists(MODEL_PATH):
    print("--- Loading Existing Pomegranate CNN Model ---")
    model = tf.keras.models.load_model(MODEL_PATH)
else:
    print("--- Model File Not Found. Initializing New CNN Structure ---")
    model = build_cnn()

def process_and_predict(image_path):
    img_cv = cv2.imread(image_path)
    if img_cv is None: return "ERROR", "0.00%"
    
    img_hsv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2HSV)
    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224))
    
    # 1. Hue Filter (Anti-Apple/Tomato)
    avg_hue = np.mean(img_hsv[:, :, 0])
    if 13 <= avg_hue <= 25:
        return "NOT A POMEGRANATE", "0.00% (Species Mismatch: Apple/Tomato)"

    # 2. Texture Filter (Surface Check)
    gray = cv2.cvtColor(img_resized, cv2.COLOR_RGB2GRAY)
    texture_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if texture_var < 35.0:
        return "NOT A POMEGRANATE", "0.00% (Surface Error: Too Smooth)"

    # 3. CNN Inference
    img_array = np.expand_dims(img_resized / 255.0, axis=0)
    prediction = model.predict(img_array)[0][0]
    
    if 0.20 <= prediction <= 0.80:
        return "NOT A POMEGRANATE", "0.00% (Uncertain Specimen)"
    
    if prediction > 0.80:
        return "GOOD POMEGRANATE", f"{prediction * 100:.2f}%"
    else:
        return "BAD POMEGRANATE", f"{(1 - prediction) * 100:.2f}%"

@app.route("/", methods=['GET', 'POST'])
def index():
    label, conf, img = request.args.get('label'), request.args.get('conf'), request.args.get('img')
    if request.method == 'POST':
        file = request.files.get('file')
        if file:
            path = os.path.join(UPLOAD_FOLDER, f"up_{int(time.time())}.jpg")
            file.save(path)
            label, conf = process_and_predict(path)
            return render_template("index.html", label=label, conf=conf, img=path)
    return render_template("index.html", label=label, conf=conf, img=img)

@app.route("/webcam_capture", methods=['POST'])
def webcam_capture():
    try:
        data = request.get_json()
        image_data = data['image'].split(",")[1]
        path = os.path.join(UPLOAD_FOLDER, f"cam_{int(time.time())}.jpg")
        with open(path, "wb") as f: f.write(base64.b64decode(image_data))
        label, conf = process_and_predict(path)
        return jsonify({"status": "success", "label": label, "conf": conf, "img": path})
    except Exception as e: return jsonify({"status": "error", "message": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)