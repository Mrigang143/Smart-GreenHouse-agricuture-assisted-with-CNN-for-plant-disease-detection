from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# 1) Load your model
model = load_model("model/model.h5")

# 2) Define your class names
class_names = [
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    
]

# 3) Define the mapping from class → suggested measures
disease_measures = {
    "Tomato_Early_blight": "Apply fungicides like chlorothalonil or mancozeb. Rotate crops annually.",
    "Tomato_healthy": "No disease detected. Keep monitoring and maintain optimal soil and water conditions.",
    "Tomato_Late_blight": "Use fungicides like chlorothalonil and remove infected plants immediately.",
   
}

# 4) Point to your test image
img_path = r"C:\Internship\plant_disease_detector\dataset\Tomato_Early_blight\00e7c4b2-3005-4558-9cfa-235e356cb7a8___RS_Erly.B 7844.JPG"
if not os.path.exists(img_path):
    print("❌ File does not exist at:", img_path)
    exit()

# 5) Load & preprocess
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

# 6) Predict
prediction = model.predict(img_array)

# 7) **Here**—compute class and lookup measures
predicted_index = np.argmax(prediction)
predicted_class = class_names[predicted_index]
suggestion = disease_measures.get(predicted_class, "No suggestion available.")

# 8) Print both
print("✅ Predicted class:   ", predicted_class)
print("💡 Suggested measures:", suggestion)
