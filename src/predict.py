import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("models/medical_model.h5")

def predict_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (256,256)) / 255.0
    img = img.reshape(1,256,256,1)

    pred = model.predict(img)[0][0]

    return "Pneumonia" if pred > 0.5 else "Normal"