
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

# --- Setup Paths and Parameters ---
dataset_path = 'dataset1'
img_size = 128
batch_size = 32
epochs = 25  # Increased epochs for potentially better training

# --- Data Augmentation and Generators ---
# Using more augmentation for a robust model
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2  # Using 20% of data for validation
)

print("Loading training data...")
train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

print("Loading validation data...")
val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# --- IMPORTANT: Verify the Class Order ---
# This prints the mapping of class names to indices. Your `class_names` list in app.py must match this order.
print("✅ Model's Class Indices:")
print(train_data.class_indices)


# --- Model Architecture ---
model = Sequential([
    # Input Layer
    Conv2D(32, (3, 3), activation='relu', input_shape=(img_size, img_size, 3)),
    MaxPooling2D(2, 2),

    # Second Layer
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    # Third Layer
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    # Flatten and Dense Layers
    Flatten(),
    Dense(512, activation='relu'), # Increased dense layer size
    Dropout(0.5), # Dropout to prevent overfitting
    Dense(train_data.num_classes, activation='softmax') # Output layer
])

model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()


# --- Callbacks for Training ---
# Ensure the 'model' directory exists
os.makedirs('model', exist_ok=True)

callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    # This saves the model with the best validation accuracy. This is the one you should use for predictions.
    ModelCheckpoint('model/best_model.h5', monitor='val_accuracy', save_best_only=True)
]

# --- Train The Model ---
history = model.fit(
    train_data,
    epochs=epochs,
    validation_data=val_data,
    callbacks=callbacks
)


# --- Plot Training History ---
def plot_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')

    plt.show()

# Call the function to display plots
plot_history(history)






# --- Save The Final Model ---
# This saves the model from the very last epoch, which might not be the best one.
model.save('model/final_model.h5')
print("✅ Final model saved to model/final_model.h5")
print("✅ Best performing model saved to model/best_model.h5")



