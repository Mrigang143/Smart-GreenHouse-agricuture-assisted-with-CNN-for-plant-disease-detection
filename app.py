from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
import os
import datetime
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# --- Basic App Setup ---
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploaded'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Load The Trained Model ---
try:
    model = tf.keras.models.load_model('model/best_model.h5')
except OSError:
    print("⚠️ Model file not found! Make sure 'model/best_model.h5' exists.")
    model = None

# --- Define Class Names and Remedies ---
class_names = [
    'Tomato_Early_blight',
    'Tomato_Late_blight',
    'Tomato_healthy'
]

disease_measures = {
    'Tomato_Early_blight': 'Apply fungicides like chlorothalonil or mancozeb. Remove and destroy infected lower leaves.',
    'Tomato_healthy': 'No disease detected. Your plant is healthy! Keep monitoring regularly.',
    'Tomato_Late_blight': 'Act quickly! Use fungicides containing chlorothalonil. Remove and destroy all affected plants.',
   
}

# --- Sensor Data Storage ---
sensor_data = {
    "temperature": "--",
    "humidity": "--",
    "soil_moisture": "--",
    "light": "--",
    "co2": "--",
    "timestamp": "--"
}

# --- Route: ESP32 sends sensor data ---
@app.route("/sensor", methods=["POST"])
def sensor():
    global sensor_data
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON received"}), 400

        sensor_data["temperature"] = data.get("temperature", "--")
        sensor_data["humidity"] = data.get("humidity", "--")
        sensor_data["soil_moisture"] = data.get("soil_moisture", "--")
        sensor_data["light"] = data.get("light", "--")
        sensor_data["co2"] = data.get("co2", "--")
        sensor_data["timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        print("✅ Received from ESP32:", sensor_data)
        return jsonify({"status": "success"}), 200

    except Exception as e:
        print("❌ Error:", e)
        return jsonify({"error": str(e)}), 500

# --- Route: Webpage fetches latest sensor data ---
@app.route("/get_data", methods=["GET"])
def get_data():
    return jsonify(sensor_data)

# --- Home Page (UI + Prediction) ---
@app.route("/", methods=['GET', 'POST'])
def index():
    prediction = None
    image_path = None
    measures = None

    if request.method == 'POST' and model is not None:
        file = request.files.get('file')
        if file and file.filename:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Preprocess image
            img = image.load_img(filepath, target_size=(128, 128))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0

            # Prediction
            result = model.predict(img_array)
            predicted_class_index = np.argmax(result)
            prediction = class_names[predicted_class_index]
            measures = disease_measures.get(prediction, "No suggestion available.")
            image_path = '/' + filepath

    return render_template("index.html",
                           prediction=prediction,
                           image_path=image_path,
                           measures=measures)

if __name__ == '__main__':
    app.run(debug=True, host="0.0.0.0", port=5000)
