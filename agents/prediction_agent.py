# agents/prediction_agent.py  (no change needed — keeping for completeness)
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

class PredictionAgent:
    def __init__(self, model_path='model/fish_model.h5'):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. Please run train_model.py first."
            )
        self.model = load_model(model_path)
        print(f"[INFO] Model loaded from {model_path}")

    def predict(self, img_path):
        img = image.load_img(img_path, target_size=(224, 224))
        arr = image.img_to_array(img) / 255.0
        arr = np.expand_dims(arr, axis=0)
        pred = self.model.predict(arr, verbose=0)[0][0]
        if pred < 0.5:
            status = "Healthy"
            confidence = 1.0 - pred
        else:
            status = "Unhealthy"
            confidence = pred
        return status, float(confidence)