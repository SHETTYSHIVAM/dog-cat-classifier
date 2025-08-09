import tensorflow as tf
from tensorflow import keras
from keras import Sequential
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, BatchNormalization, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
from PIL import Image
import numpy as np

h, w = 128, 128
batch_size = 32
model_path = "./model/dog_cat_model.keras"
print(os.getcwd())

path = "./data/dogs_vs_cats"
train_ds = os.path.join(path, "train")
test_ds = os.path.join(path, "test")

def build_model():
    model = Sequential()

    model.add(Conv2D(32, kernel_size=(3, 3), padding='valid', activation='relu', input_shape=(128, 128, 3)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=2, padding='valid'))
    model.add(Dropout(0.2))
    model.add(Conv2D(64, kernel_size=(3, 3), padding='valid', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=2, padding='valid'))
    model.add(Dropout(0.2))
    model.add(Conv2D(128, kernel_size=(3, 3), padding='valid', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=2, padding='valid'))
    model.add(Dropout(0.2))
    model.add(Conv2D(256, kernel_size=(3, 3), padding='valid', activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=2, padding='valid'))

    model.add(Flatten())

    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model

def train_model():

    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2,
        rotation_range=0.2,
        width_shift_range=0.2,
        height_shift_range=0.2,
        fill_mode='nearest'
    )
    val_datagen = ImageDataGenerator(
        rescale=1. / 255,
        validation_split=0.2,

    )
    train_gen = train_datagen.flow_from_directory(
        train_ds,
        target_size=(h, w),
        batch_size=batch_size,
        class_mode='binary',
        subset='training'
    )

    val_gen = val_datagen.flow_from_directory(
        train_ds,
        target_size=(h, w),
        batch_size=batch_size,
        class_mode='binary',
        subset='validation'
    )

    model = build_model()
    callback = keras.callbacks.EarlyStopping(monitor='val_accuracy', mode='max', restore_best_weights=True, patience=5)
    history = model.fit(train_gen, steps_per_epoch=train_gen.samples // batch_size, epochs=20, validation_data=val_gen,
                        validation_steps=val_gen.samples // batch_size, callbacks=[callback])

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save(model_path)
    return history.history

def predict_model(image: Image.Image):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Please run train_model() first."
        )
    model = tf.keras.models.load_model(model_path)
    image = image.resize((h, w))
    image = image.convert("RGB")
    img_array = np.array(image) / 255.0
    img_tensor = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_tensor)[0][0]
    confidence = round(float(prediction), 3)

    return {"class": "Dog" if confidence > 0.5 else "Cat", "confidence": confidence}


