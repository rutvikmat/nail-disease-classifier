# train_model.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Input, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import json

# 1. Data Preprocessing Setup
IMG_HEIGHT, IMG_WIDTH = 224, 224 # MobileNetV2 prefers 224x224
BATCH_SIZE = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

validation_datagen = ImageDataGenerator(rescale=1./255)

# Update with your dataset path
train_generator = train_datagen.flow_from_directory(
    'dataset/train',
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

validation_generator = validation_datagen.flow_from_directory(
    'dataset/validation',
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# Get class names for saving later
class_names = list(train_generator.class_indices.keys())

# 2. Build the Model using Transfer Learning
IMG_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 3)

# Load the pre-trained base model (MobileNetV2) without its top layer
base_model = MobileNetV2(input_shape=IMG_SHAPE,
                         include_top=False,
                         weights='imagenet')

# Freeze the convolutional base to prevent its weights from being updated
base_model.trainable = False

# Add our custom classifier on top
inputs = Input(shape=IMG_SHAPE)
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x) # Pool features to a single vector
x = Dropout(0.5)(x) # Add dropout for regularization
outputs = Dense(len(class_names), activation='softmax')(x) # Final output layer

model = Model(inputs, outputs)

# 3. Compile the Model
# Use a lower learning rate for transfer learning
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# 4. Train the Model
EPOCHS = 15
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // BATCH_SIZE
)

# 5. Save the Model
model.save('model/nail_classifier.h5')
print("\nModel saved successfully to model/nail_classifier.h5")

# 6. Save the Class Names
with open('model/class_names.json', 'w') as f:
    json.dump(class_names, f)
print(f"Class names saved to model/class_names.json: {class_names}")