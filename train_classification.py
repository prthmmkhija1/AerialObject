import os

import matplotlib
matplotlib.use('Agg')  # write figures to disk instead of opening a blocking window
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
TRAIN_DIR = 'classification_dataset/train'
VALID_DIR = 'classification_dataset/valid'
TEST_DIR = 'classification_dataset/test'
MODEL_PATH = 'best_classification_model.h5'

HEAD_EPOCHS = 25
FINETUNE_EPOCHS = 15
# MobileNetV2 is 154 layers; unfreezing the last block group is the usual
# second-phase recipe -- enough to adapt, small enough not to wreck the features.
UNFREEZE_FROM = 100

# MobileNetV2's ImageNet weights expect inputs scaled to [-1, 1] by
# preprocess_input, NOT the [0, 1] that rescale=1./255 produces. Feeding the
# frozen backbone the wrong range means every pretrained filter sees
# out-of-distribution input. app.py must use this same function.
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

validation_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

validation_generator = validation_datagen.flow_from_directory(
    VALID_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

print(f"Class indices: {train_generator.class_indices}")

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)

base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()


def callbacks_for(patience):
    """Both callbacks watch val_accuracy.

    They used to disagree -- EarlyStopping restored the best val_loss weights
    and then load_weights immediately overwrote them with the best val_accuracy
    checkpoint, so "best" meant two different things.
    """
    return [
        EarlyStopping(monitor='val_accuracy', mode='max', patience=patience,
                      restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True,
                        mode='max'),
    ]


print("\n=== Phase 1: training the classifier head (backbone frozen) ===")
history = model.fit(
    train_generator,
    epochs=HEAD_EPOCHS,
    validation_data=validation_generator,
    callbacks=callbacks_for(patience=5)
)

# Phase 2: let the top of the backbone adapt to aerial imagery. The learning
# rate drops by 10x -- at 1e-4 the pretrained weights would be washed out.
print(f"\n=== Phase 2: fine-tuning from layer {UNFREEZE_FROM} of {len(base_model.layers)} ===")
base_model.trainable = True
for layer in base_model.layers[:UNFREEZE_FROM]:
    layer.trainable = False
# BatchNorm layers must stay in inference mode or their running statistics
# shift under the small fine-tuning batches and destroy the frozen features.
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=0.00001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_ft = model.fit(
    train_generator,
    epochs=FINETUNE_EPOCHS,
    validation_data=validation_generator,
    callbacks=callbacks_for(patience=5)
)

print("Loading best model for evaluation...")
model.load_weights(MODEL_PATH)

test_loss, test_accuracy = model.evaluate(test_generator)
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Loss: {test_loss:.4f}")

y_pred_probs = model.predict(test_generator)
y_pred = (y_pred_probs > 0.5).astype("int32").flatten()

y_true = test_generator.classes

class_labels = list(train_generator.class_indices.keys())
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_labels))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels,
            yticklabels=class_labels)
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('confusion_matrix.png', dpi=120, bbox_inches='tight')
plt.close()


def joined(key):
    """Stitch the two phases into one curve."""
    return history.history[key] + history_ft.history[key]


plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(joined('accuracy'), label='Train Accuracy')
plt.plot(joined('val_accuracy'), label='Validation Accuracy')
plt.axvline(len(history.history['accuracy']) - 0.5, color='grey', ls='--', lw=1)
plt.legend()
plt.title('Model Accuracy (dashed = fine-tuning starts)')

plt.subplot(1, 2, 2)
plt.plot(joined('loss'), label='Train Loss')
plt.plot(joined('val_loss'), label='Validation Loss')
plt.axvline(len(history.history['loss']) - 0.5, color='grey', ls='--', lw=1)
plt.legend()
plt.title('Model Loss')
plt.savefig('training_curves.png', dpi=120, bbox_inches='tight')
plt.close()
print("Saved confusion_matrix.png and training_curves.png")
