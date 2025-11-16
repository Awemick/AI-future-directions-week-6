import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2
import os
import warnings
warnings.filterwarnings('ignore')

from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Activation, Dropout, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from glob import glob
import tensorflow as tf

# Define paths
train_path = "../../datasets/DATASET/TRAIN/"
test_path = "../../datasets/DATASET/TEST/"

# Check dataset structure
print("Train classes:", os.listdir(train_path))
print("Test classes:", os.listdir(test_path))

# Get number of classes
class_names = glob(train_path + '/*')
number_of_classes = len(class_names)
print("Number of classes:", number_of_classes)

# Build model
model = Sequential()
model.add(Conv2D(32, (3,3), input_shape=(224,224,3)))
model.add(Activation("relu"))
model.add(MaxPooling2D())

model.add(Conv2D(64, (3,3)))
model.add(Activation("relu"))
model.add(MaxPooling2D())

model.add(Conv2D(128, (3,3)))
model.add(Activation("relu"))
model.add(MaxPooling2D())

model.add(Flatten())
model.add(Dense(256))
model.add(Activation("relu"))
model.add(Dropout(0.5))
model.add(Dense(64))
model.add(Activation("relu"))
model.add(Dropout(0.5))
model.add(Dense(number_of_classes))
model.add(Activation("softmax"))


model.compile(loss="categorical_crossentropy",
              optimizer="adam",
              metrics=["accuracy"])
model.summary()

# Create data generators
train_datagen = ImageDataGenerator(rescale=1./255,
                                   shear_range=0.3,
                                   horizontal_flip=True,
                                   vertical_flip=True,
                                   zoom_range=0.3)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=(224,224),
    batch_size=32,
    color_mode="rgb",
    class_mode="categorical")

test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=(224,224),
    batch_size=32,
    color_mode="rgb",
    class_mode="categorical")

# Train the model
history = model.fit(
    train_generator,
    epochs=1,
    validation_data=test_generator
)

# Evaluate
test_loss, test_acc = model.evaluate(test_generator)
print(f'Test accuracy: {test_acc:.4f}')

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the model
with open('waste_classifier.tflite', 'wb') as f:
    f.write(tflite_model)

print('Model converted and saved as waste_classifier.tflite')
print(f'Model size: {len(tflite_model)} bytes')