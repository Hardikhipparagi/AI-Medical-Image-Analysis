from src.preprocess import load_data
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix, accuracy_score
import numpy as np

train, test = load_data()
model = load_model("models/medical_model.h5")

y_true = test.classes
y_pred = model.predict(test)
y_pred = np.round(y_pred)

print("Accuracy:", accuracy_score(y_true, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))