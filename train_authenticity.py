"""
NoteCheck - trains a SECOND model that only answers:  real note  or  imitation (play-money) note?

Run AFTER you have images in notes_dataset/ImitationNote:
    python train_authenticity.py

Real  = every image in the 7 denomination folders.
Imitation = every image in notes_dataset/ImitationNote.
Because it ignores the denomination, it can learn what toy notes look like in general.

Outputs: auth_model.keras, auth_confusion_matrix.png
"""
import os
import random

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = "notes_dataset"
IMITATION = "ImitationNote"
IMG_SIZE = (224, 224)
BATCH = 16
EPOCHS = 25
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE

random.seed(SEED)

# ---------- 1. Collect image paths ----------
real, fake = [], []
for c in sorted(os.listdir(DATA_DIR)):
    folder = os.path.join(DATA_DIR, c)
    if not os.path.isdir(folder):
        continue
    for name in sorted(os.listdir(folder)):
        if name.lower().endswith((".jpg", ".jpeg", ".png")):
            (fake if c == IMITATION else real).append(os.path.join(folder, name))
print("Real note images:", len(real), "  Imitation images:", len(fake))
if len(fake) < 10:
    raise SystemExit("Need at least 10 images in notes_dataset/ImitationNote. Add more and run again.")


def split(paths):
    paths = paths[:]
    random.shuffle(paths)
    k = max(2, int(0.2 * len(paths)))
    return paths[k:], paths[:k]     # train, validation


real_tr, real_va = split(real)
fake_tr, fake_va = split(fake)
train_paths = real_tr + fake_tr
train_labels = [0.0] * len(real_tr) + [1.0] * len(fake_tr)    # 1 = imitation
val_paths = real_va + fake_va
val_labels = [0.0] * len(real_va) + [1.0] * len(fake_va)
print("Training:", len(train_paths), " Validation:", len(val_paths),
      "(imitation in validation: %d)" % len(fake_va))


# ---------- 2. Data pipeline ----------
def load_image(path, label):
    data = tf.io.read_file(path)
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img.set_shape(IMG_SIZE + (3,))
    return img, label


augment = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomBrightness(0.2),
    tf.keras.layers.RandomContrast(0.2),
])
prep = tf.keras.applications.mobilenet_v2.preprocess_input


def make_ds(paths, labels, training):
    ds = tf.data.Dataset.from_tensor_slices((tf.constant(paths), tf.constant(labels, dtype=tf.float32)))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE).batch(BATCH)
    if training:
        ds = ds.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=AUTOTUNE)
    ds = ds.map(lambda x, y: (prep(x), y), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


train_ds = make_ds(train_paths, train_labels, True)
val_ds = make_ds(val_paths, val_labels, False)

# the imitation class is much smaller, so give it more weight
total = len(train_paths)
class_weight = {0: total / (2.0 * len(real_tr)), 1: total / (2.0 * len(fake_tr))}
print("Class weights:", class_weight)

# ---------- 3. Model ----------
base = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
base.trainable = False
x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
x = tf.keras.layers.Dropout(0.3)(x)
out = tf.keras.layers.Dense(1, activation="sigmoid")(x)      # = probability of IMITATION
model = tf.keras.Model(base.input, out)
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=["accuracy"])

history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, class_weight=class_weight,
                    callbacks=[tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)])

# ---------- 4. Save first ----------
model.save("auth_model.keras")
print("Saved auth_model.keras")

# ---------- 5. Evaluate (labels and predictions in the SAME pass) ----------
y_true_list, y_prob_list = [], []
for xb, yb in val_ds:
    y_true_list.append(yb.numpy().ravel())
    y_prob_list.append(model.predict(xb, verbose=0).ravel())
y_true = np.concatenate(y_true_list).astype(int)
y_prob = np.concatenate(y_prob_list)

for thr in (0.5, 0.4, 0.3):
    y_pred = (y_prob >= thr).astype(int)
    print("\n--- Flag as imitation when score >= %.1f ---" % thr)
    print(classification_report(y_true, y_pred, labels=[0, 1],
                                target_names=["genuine", "imitation"], zero_division=0))
    print("Confusion matrix (rows = actual, columns = predicted):\n",
          confusion_matrix(y_true, y_pred, labels=[0, 1]))

y_pred = (y_prob >= 0.5).astype(int)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
plt.figure(figsize=(4, 4))
plt.imshow(cm, cmap="Blues")
plt.xticks([0, 1], ["genuine", "imitation"])
plt.yticks([0, 1], ["genuine", "imitation"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Real vs Imitation")
plt.tight_layout()
plt.savefig("auth_confusion_matrix.png", dpi=150)
print("Done.")
