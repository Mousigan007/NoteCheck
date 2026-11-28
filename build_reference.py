"""
NoteCheck - builds the reference file for the EXPERIMENTAL "unusual photo" check.

Run AFTER train.py:   python build_reference.py

Uses ONLY the genuine-note folders (the ImitationNote folder is skipped).
For each genuine image it measures how far it is from its 3 nearest neighbours,
and saves those features plus a "normal distance" limit to genuine_ref.npz.
"""
import os

import numpy as np
import tensorflow as tf

DATA_DIR = "notes_dataset"
IMITATION = "ImitationNote"
IMG_SIZE = (224, 224)
K = 3   # must match K in app.py

model = tf.keras.models.load_model("note_model.keras")
gap = [l for l in model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D)][0]
feat_model = tf.keras.Model(model.input, gap.output)
prep = tf.keras.applications.mobilenet_v2.preprocess_input

paths = []
for c in sorted(os.listdir(DATA_DIR)):
    folder = os.path.join(DATA_DIR, c)
    if not os.path.isdir(folder) or c == IMITATION:
        continue
    for name in sorted(os.listdir(folder)):
        if name.lower().endswith((".jpg", ".jpeg", ".png")):
            paths.append(os.path.join(folder, name))
print("Genuine images found:", len(paths))

embs = []
for i in range(0, len(paths), 32):
    chunk = paths[i:i + 32]
    batch = np.stack([tf.keras.utils.img_to_array(tf.keras.utils.load_img(p, target_size=IMG_SIZE))
                      for p in chunk])
    embs.append(feat_model.predict(prep(batch.copy()), verbose=0))
E = np.concatenate(embs).astype("float32")
E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

# cosine distance between every pair of images; ignore each image's distance to itself
D = 1.0 - E @ E.T
np.fill_diagonal(D, np.inf)
knn = np.sort(D, axis=1)[:, :K].mean(axis=1)

threshold = float(np.percentile(knn, 95))
np.savez("genuine_ref.npz", ref=E, threshold=threshold)

print("Typical distance (median): %.4f" % np.median(knn))
print("Limit (95th percentile):   %.4f" % threshold)
print("Saved genuine_ref.npz")
