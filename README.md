# NoteCheck - Indian Currency Denomination Recognition (CNN + Grad-CAM + Tamil Voice)

## Abstract

**Title:** NoteCheck: An Explainable Deep Learning System for Indian Currency Note Denomination Recognition with Multilingual Voice Output

Identifying currency notes is difficult for visually impaired people, elderly users and people unfamiliar with the Indian note series, and mistakes at the counter are common. This project proposes NoteCheck, a web-based system that recognises the denomination of an Indian currency note (Rs. 10, 20, 50, 100, 200, 500 and 2000) from a photograph taken with an ordinary camera or mobile phone.

The system uses a Convolutional Neural Network built with transfer learning (MobileNetV2) trained on a labelled dataset of Indian note images. Preprocessing and data augmentation (rotation, zoom, brightness and contrast change) improve robustness to real-world photos. The user uploads a photo through a Streamlit interface and receives the predicted denomination with a confidence score and the top three predictions. Unlike most existing systems that output only a label, NoteCheck adds Grad-CAM heatmaps that show which regions of the note influenced the decision, and speaks the result aloud in English or Tamil. A checklist of security features to verify by hand is displayed, and every scan is stored in an SQLite database for history and CSV export.

The project is implemented in Python using TensorFlow/Keras, OpenCV, Streamlit, gTTS and SQLite. Performance is evaluated using accuracy, precision, recall, F1-score and a confusion matrix. The system recognises denominations only; detecting counterfeit notes is identified as future work.

**Keywords:** Image Classification, CNN, Transfer Learning, Grad-CAM, Explainable AI, Indian Currency, Assistive Technology, Streamlit

## Steps (VS Code, Windows)

1. Open the terminal in the NoteCheck folder with `(venv)` showing.
2. Put the new `train.py` and `app.py` in the folder (replace the old ones).
3. Build the dataset from the idcur download (one folder per denomination):
```
foreach ($split in "Train","Test") { Get-ChildItem "$env:USERPROFILE\Downloads\idcur\$split" -Directory | ForEach-Object { $dest = "notes_dataset\$($_.Name)"; New-Item -ItemType Directory -Force $dest | Out-Null; Get-ChildItem $_.FullName -File | ForEach-Object { Copy-Item $_.FullName ("$dest\{0}_{1}" -f $split, $_.Name) } } }
```
4. Check the counts (7 folders, about 195 images in total):
```
Get-ChildItem notes_dataset -Directory | ForEach-Object { "$($_.Name): $((Get-ChildItem $_.FullName -File).Count)" }
```
5. Train (wait for `Done.`):
```
python train.py
```
6. Run the app (Ctrl+C stops it):
```
streamlit run app.py
```

## Viva answers (short)
- **Why transfer learning?** The dataset is small; MobileNetV2 already learned edges and textures from ImageNet, so only the last layer is trained.
- **Why MobileNetV2?** Light and fast, and can later be converted to TensorFlow Lite for a mobile app.
- **What is Grad-CAM?** It uses the gradients of the predicted class to highlight the image regions that influenced the decision, so the result is explainable.
- **Why no horizontal flip in augmentation?** A mirrored note does not exist in real life.
- **Why Tamil voice?** To help elderly and visually impaired users who are more comfortable in their own language.
- **Why not fake note detection?** No public labelled dataset with both genuine and counterfeit Indian notes was available; we checked and found the data we had was only genuine notes. It is listed as future work.
- **Limitations?** Small dataset (about 195 images), so accuracy numbers on the small validation set are noisy; old and new note series are mixed; works best on clear, well-lit photos; does not verify genuineness.
- **Future work?** Larger dataset, counterfeit detection with real fake-note data, TensorFlow Lite mobile app, per-denomination security feature checking.

## Troubleshooting
- `FileNotFoundError: notes_dataset`: run step 3 from the NoteCheck folder.
- Low accuracy: only about 28 images per class. Add more note photos to each folder and train again.
- Model files not found in the app: run `python train.py` first and wait for `Saved note_model.keras`.
- Voice output missing: gTTS needs an internet connection.
