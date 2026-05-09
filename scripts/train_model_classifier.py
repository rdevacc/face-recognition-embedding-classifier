import tensorflow as tf
import pickle

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Dense,
    GlobalAveragePooling2D,
    Dropout
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from pathlib import Path


# =========================
# CONFIG
# =========================

TRAIN_DIR = "dataset/augmented_train"
VAL_DIR = "dataset/val"

MODEL_OUTPUT = "model/classifier/face_classifier.keras"

CLASS_NAMES_OUTPUT = (
    Path(MODEL_OUTPUT).parent /
    "class_names.pkl"
)

IMAGE_SIZE = (224, 224)

BATCH_SIZE = 16
EPOCHS = 10

LEARNING_RATE = 0.0001



# =========================
# LABEL MAPPING
# =========================

LABEL_MAPPING = {
    "Rizky": "Rizky",
    "Yuli": "Yuli"
}


# =========================
# CREATE MODEL FOLDER
# =========================

Path(MODEL_OUTPUT).parent.mkdir(
    parents=True,
    exist_ok=True
)


# =========================
# DATA GENERATOR
# =========================

train_datagen = ImageDataGenerator(

    rescale=1.0 / 255,

    rotation_range=10,

    zoom_range=0.1,

    width_shift_range=0.1,
    height_shift_range=0.1,

    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)


# =========================
# LOAD DATASET
# =========================

train_generator = train_datagen.flow_from_directory(

    TRAIN_DIR,

    target_size=IMAGE_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical"
)

val_generator = val_datagen.flow_from_directory(

    VAL_DIR,

    target_size=IMAGE_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical"
)


# =========================
# TOTAL CLASS
# =========================

NUM_CLASSES = len(
    train_generator.class_indices
)

print("\n===== DATASET INFO =====")
print(f"Total Class : {NUM_CLASSES}")
print("========================\n")


# =========================
# SAVE CLASS NAMES
# =========================

class_names = sorted(

    train_generator.class_indices,

    key=lambda x:
    train_generator.class_indices[x]
)

class_names = [

    LABEL_MAPPING.get(
        class_name,
        class_name
    )

    for class_name in class_names
]

with open(
    CLASS_NAMES_OUTPUT,
    "wb"
) as f:

    pickle.dump(
        class_names,
        f
    )

print(f"Saved Class Names : {CLASS_NAMES_OUTPUT}")


# =========================
# LOAD BASE MODEL
# =========================

base_model = MobileNetV2(

    weights="imagenet",

    include_top=False,

    input_shape=(
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        3
    )
)


# =========================
# FREEZE BASE MODEL
# =========================

base_model.trainable = False


# =========================
# BUILD CLASSIFIER
# =========================

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dropout(0.3)(x)

x = Dense(
    128,
    activation="relu"
)(x)

x = Dropout(0.2)(x)

predictions = Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = Model(
    inputs=base_model.input,
    outputs=predictions
)


# =========================
# COMPILE MODEL
# =========================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)


# =========================
# MODEL SUMMARY
# =========================

model.summary()


# =========================
# CALLBACKS
# =========================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(

        MODEL_OUTPUT,

        monitor="val_accuracy",

        save_best_only=True
    )
]


# =========================
# TRAIN
# =========================

print("\n===== TRAINING START =====\n")

history = model.fit(

    train_generator,

    validation_data=val_generator,

    epochs=EPOCHS,

    callbacks=callbacks
)


# =========================
# SAVE FINAL MODEL
# =========================

model.save(
    MODEL_OUTPUT
)


# =========================
# DONE
# =========================

print("\n===== TRAINING DONE =====")
print(f"Saved Model : {MODEL_OUTPUT}")
print(f"Saved Class Names : {CLASS_NAMES_OUTPUT}")
print("=========================")