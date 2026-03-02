# -*- coding: utf-8 -*-
"""
Created on Wed Jan 28 19:56:34 2026

@author: Raghunath HV
"""

from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense 
from tensorflow.keras.preprocessing.image import ImageDataGenerator 
import tensorflow as tf 
import pandas as pd 
import matplotlib.pyplot as plt 
# ----------------------------- 
# CNN Model 
# ----------------------------- 
classifier = Sequential() 
classifier.add(Conv2D(32, (3, 3), activation='relu', 
input_shape=(32, 32, 3))) 
classifier.add(MaxPooling2D(pool_size=(2, 2))) 
classifier.add(Conv2D(64, (3, 3), activation='relu')) 
classifier.add(MaxPooling2D(pool_size=(2, 2))) 
classifier.add(Flatten()) 
classifier.add(Dense(128, activation='relu')) 
classifier.add(Dense(10, activation='softmax'))  # 10 classes 
# ----------------------------- 
# Compile 
# ----------------------------- 
classifier.compile( 
optimizer='adam', 
loss='categorical_crossentropy', 
metrics=['accuracy'] 
) 
# ----------------------------- 
# Data Generators (Directory) 
# ----------------------------- 
train_datagen = ImageDataGenerator( 
rescale=1./255, 
shear_range=0.2, 
zoom_range=0.2, 
horizontal_flip=True 
) 
test_datagen = ImageDataGenerator(rescale=1./255) 
training_set = train_datagen.flow_from_directory( 
'data/train', 
target_size=(32, 32), 
batch_size=32, 
class_mode='categorical' 
) 
test_set = test_datagen.flow_from_directory( 
'data/val', 
target_size=(32, 32), 
batch_size=32, 
class_mode='categorical' 
) 
# ----------------------------- 
# Training 
# ----------------------------- 
csv_logger = tf.keras.callbacks.CSVLogger('metrics.csv') 
classifier.fit( 
training_set, 
epochs=20, 
validation_data=test_set, 
callbacks=[csv_logger] 
) 
# ----------------------------- 
# Save Model 
# ----------------------------- 
classifier.save('cifar10_directory_cnn.h5') 
# ----------------------------- 
# Plot Accuracy & Loss 
# ----------------------------- 
data = pd.read_csv('metrics.csv') 
plt.plot(data['epoch'], data['accuracy'], label='accuracy') 
plt.plot(data['epoch'], data['loss'], label='loss') 
plt.xlabel('Epoch') 
plt.ylabel('Accuracy / Loss') 
plt.title('CNN CIFAR-Style Classification') 
plt.legend() 
plt.show() 