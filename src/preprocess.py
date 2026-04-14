import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_data():
    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        zoom_range=0.1,
        horizontal_flip=True
    )

    train = datagen.flow_from_directory(
        "data/train",
        target_size=(256,256),
        color_mode="grayscale",
        batch_size=32,
        class_mode="binary"
    )

    test = datagen.flow_from_directory(
        "data/test",
        target_size=(256,256),
        color_mode="grayscale",
        batch_size=32,
        class_mode="binary"
    )

    return train, test