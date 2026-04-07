import tensorflow as tf
from tensorflow.keras import layers, models
import os

# 1. Load Dataset with 80/20 Split
data_dir = 'dataset/'

train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

# 2. Build a Custom CNN Architecture
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(224, 224, 3)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid') # 1 = Good, 0 = Bad
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 3. Train the Model
print("Starting Training...")
model.fit(train_ds, validation_data=val_ds, epochs=15)

# 4. Save the Trained "Brain"
model.save('pomegranate_cnn_model.keras')
print("Model trained and saved as 'pomegranate_cnn_model.keras'!")