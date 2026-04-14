from src.preprocess import load_data
from src.model import build_model

train, test = load_data()
model = build_model()

history = model.fit(train, epochs=10, validation_data=test)

model.save("models/medical_model.h5")

import matplotlib.pyplot as plt

plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.legend()
plt.savefig("outputs/accuracy.png")