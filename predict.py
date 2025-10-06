import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load the model
model = load_model('model/model.h5')


# Class labels
class_names = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite"
]

# Remedies
remedies = {
    "Tomato_Bacterial_spot": "Use copper-based fungicides. Avoid overhead watering.",
    "Tomato_Early_blight": "Remove affected leaves. Apply chlorothalonil-based fungicide.",
    "Tomato_healthy": "Plant is healthy! Maintain proper care.",
    "Tomato_Late_blight": "Destroy infected plants. Use protective fungicide like Mancozeb.",
    "Tomato_Leaf_Mold": "Improve air circulation. Use fungicide if needed.",
    "Tomato_Septoria_leaf_spot": "Remove lower leaves. Use fungicides like chlorothalonil.",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Spray neem oil or insecticidal soap."
}

def predict_disease(img_path):
    img = image.load_img(img_path, target_size=(128, 128))
    img_tensor = image.img_to_array(img)
    img_tensor = np.expand_dims(img_tensor, axis=0) / 255.0

    prediction = model.predict(img_tensor)
    predicted_class = class_names[np.argmax(prediction)]

    remedy = remedies[predicted_class]
    return predicted_class, remedy
