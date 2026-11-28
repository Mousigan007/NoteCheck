"""
NoteCheck - training script.

Recognises the 7 Indian note denominations and, if a folder called ImitationNote
exists, also recognises imitation / play-money notes.

Expected dataset layout (one folder per class):
    notes_dataset/
        Tennote/  Twentynote/  Fiftynote/  1Hundrednote/
        2Hundrednote/  5Hundrednote/  2Thousandnote/
        ImitationNote/     <- optional: play-money / toy notes

Outputs: note_model.keras, class_names.json, confusion_matrix.png, accuracy_curve.png
"""
import json
import os

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = "notes_dataset"
IMG_SIZE = (224, 224)
BATCH = 16
EPOCHS = 20
SEED = 42

# ---------- 1. Load data ----------
# Both calls use the same seed and both shuffle, so the split is consistent.
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="int")
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="int")

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)
with open("class_names.json", "w") as f:
    json.dump(class_names, f)

# class weights: stops a class with many more images from dominating
counts = []
for c in class_names:
    folder = os.path.join(DATA_DIR, c)
    counts.append(len([n for n in os.listdir(folder) if os.path.isfile(os.path.join(folder, n))]))
total = sum(counts)
class_weight = {i: total / (num_classes * n) for i, n in enumerate(counts)}
print("Images per class:", dict(zip(class_names, counts)))

# ---------- 2. Augmentation (training only) + preprocessing ----------
# No horizontal flip: a mirrored note would be a note that does not exist.
augment = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomBrightness(0.2),
    tf.keras.layers.RandomContrast(0.2),
])
prep = tf.keras.applications.mobilenet_v2.preprocess_input
AUTOTUNE = tf.data.AUTOTUNE

train_ds = (train_ds
            .map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=AUTOTUNE)
            .map(lambda x, y: (prep(x), y), num_parallel_calls=AUTOTUNE)
            .prefetch(AUTOTUNE))
val_ds = val_ds.map(lambda x, y: (prep(x), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

# ---------- 3. Model (MobileNetV2 transfer learning) ----------
base = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
base.trainable = False

x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
x = tf.keras.layers.Dropout(0.3)(x)
out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
model = tf.keras.Model(base.input, out)   # flat model so Grad-CAM can find 'out_relu'

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
]
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
                    class_weight=class_weight, callbacks=callbacks)

# ---------- 4. Save the model first (so training is never lost) ----------
model.save("note_model.keras")
print("Saved note_model.keras")

# ---------- 5. Evaluate ----------
# Labels and predictions are collected in the SAME pass so they always line up.
y_true_list, y_pred_list = [], []
for xb, yb in val_ds:
    probs = model.predict(xb, verbose=0)
    y_true_list.append(yb.numpy().ravel())
    y_pred_list.append(np.argmax(probs, axis=1))
y_true = np.concatenate(y_true_list).astype(int)
y_pred = np.concatenate(y_pred_list).astype(int)

labels = list(range(num_classes))
print("Validation images per class:", dict(zip(class_names, np.bincount(y_true, minlength=num_classes))))
print("Validation accuracy: %.1f%%" % (100.0 * np.mean(y_true == y_pred)))
print(classification_report(y_true, y_pred, labels=labels,
                            target_names=class_names, zero_division=0))
cm = confusion_matrix(y_true, y_pred, labels=labels)
print("Confusion matrix:\n", cm)

plt.figure(figsize=(8, 7))
plt.imshow(cm, cmap="Blues")
plt.xticks(labels, class_names, rotation=45, ha="right")
plt.yticks(labels, class_names)
for i in range(num_classes):
    for j in range(num_classes):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)

# accuracy curve for the report
plt.figure()
plt.plot(history.history["accuracy"], label="train")
plt.plot(history.history["val_accuracy"], label="validation")
plt.legend()
plt.title("Accuracy")
plt.savefig("accuracy_curve.png", dpi=150)
print("Done.")
