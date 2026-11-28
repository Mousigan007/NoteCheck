"""
NoteCheck - Streamlit app (version 5)

* Denomination recognition (note_model.keras) with Grad-CAM
* Real-vs-imitation (play-money) check (auth_model.keras)
* EXPERIMENTAL unusual-photo check (genuine_ref.npz)
* English / Tamil voice and scan history

Run:  streamlit run app.py
Needs: note_model.keras + class_names.json   (python train.py)
       auth_model.keras                      (python train_authenticity.py)
       genuine_ref.npz                       (python build_reference.py)
"""
import io
import json
import os
import sqlite3
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)
DB = "history.db"
REF_FILE = "genuine_ref.npz"
AUTH_FILE = "auth_model.keras"
IMITATION = "ImitationNote"
UNSURE_BELOW = 60        # percent
K = 3                    # must match build_reference.py

st.set_page_config(page_title="NoteCheck", page_icon="💵", layout="centered")

# dataset folder name -> value and spoken names
NOTES = {
    "Tennote": {"value": 10, "en": "ten rupee", "ta": "பத்து ரூபாய்"},
    "Twentynote": {"value": 20, "en": "twenty rupee", "ta": "இருபது ரூபாய்"},
    "Fiftynote": {"value": 50, "en": "fifty rupee", "ta": "ஐம்பது ரூபாய்"},
    "1Hundrednote": {"value": 100, "en": "one hundred rupee", "ta": "நூறு ரூபாய்"},
    "2Hundrednote": {"value": 200, "en": "two hundred rupee", "ta": "இருநூறு ரூபாய்"},
    "5Hundrednote": {"value": 500, "en": "five hundred rupee", "ta": "ஐநூறு ரூபாய்"},
    "2Thousandnote": {"value": 2000, "en": "two thousand rupee", "ta": "இரண்டாயிரம் ரூபாய்"},
}


def note_info(class_name):
    return NOTES.get(class_name, {"value": class_name, "en": str(class_name), "ta": str(class_name)})


def note_label(class_name):
    if class_name == IMITATION:
        return "Imitation"
    return f"₹{note_info(class_name)['value']}"


# ---------------- database ----------------
def init_db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS scans(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        time TEXT, filename TEXT, result TEXT, confidence REAL)""")
    con.commit()
    con.close()


def save_scan(filename, result, confidence):
    con = sqlite3.connect(DB)
    con.execute("INSERT INTO scans(time, filename, result, confidence) VALUES (?,?,?,?)",
                (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), filename, result, confidence))
    con.commit()
    con.close()


def load_history():
    con = sqlite3.connect(DB)
    df = pd.read_sql_query(
        "SELECT time, filename, result, confidence FROM scans ORDER BY id DESC LIMIT 50", con)
    con.close()
    return df


# ---------------- models ----------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("note_model.keras")
    with open("class_names.json") as f:
        names = json.load(f)
    grad_model = tf.keras.Model(
        model.input, [model.get_layer("out_relu").output, model.output])
    gap = [l for l in model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D)][0]
    feat_model = tf.keras.Model(model.input, gap.output)
    ref, base_thr = None, None
    if os.path.exists(REF_FILE):
        data = np.load(REF_FILE)
        ref, base_thr = data["ref"], float(data["threshold"])
    auth_model = tf.keras.models.load_model(AUTH_FILE) if os.path.exists(AUTH_FILE) else None
    return model, grad_model, feat_model, names, ref, base_thr, auth_model


def preprocess(img: Image.Image):
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    # keep the picture for display BEFORE preprocessing: preprocess_input can
    # change a numpy array in place, which turned the displayed image black
    rgb = arr.astype(np.uint8)
    batch = tf.keras.applications.mobilenet_v2.preprocess_input(np.expand_dims(arr.copy(), 0))
    return rgb, batch


def gradcam(grad_model, batch, class_idx):
    """Heatmap (0..1) showing which regions pushed the model towards class_idx."""
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(batch)
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam).numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def overlay(rgb_uint8, cam):
    cam = cv2.resize(cam, IMG_SIZE)
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb_uint8, 0.6, heat, 0.4, 0)


def difference_score(feat_model, batch, ref):
    """Mean cosine distance to the K nearest genuine-note photos (bigger = more unusual)."""
    e = feat_model.predict(batch, verbose=0)[0].astype("float32")
    e = e / (np.linalg.norm(e) + 1e-9)
    dists = 1.0 - ref @ e
    return float(np.sort(dists)[:K].mean())


# ---------------- text (English / Tamil) ----------------
TEXT = {
    "English": {
        "found": lambda info: f"This looks like a ₹{info['value']} note.",
        "imitation": lambda info: f"This looks like an IMITATION (play-money / fake) ₹{info['value']} note. "
                                  "It is not real currency.",
        "no_imitation": lambda p: f"No sign of an imitation note was found (imitation score {p}%). "
                                  "This is NOT proof that the note is genuine.",
        "conf": "Confidence",
        "imit_score": "Imitation score",
        "unsure": "The model is not very sure of the amount. Try a clearer, well-lit photo of the whole note.",
        "voice": lambda info, c: f"This looks like a {info['en']} note. Confidence {c} percent.",
        "voice_imitation": lambda info: f"Warning. This looks like an imitation {info['en']} note, not real currency.",
        "voice_unsure": "I am not sure. Please take a clearer photo and try again.",
        "voice_unusual": " Please verify the note by hand or at a bank.",
        "cam_caption": "Grad-CAM: regions the model focused on (for the amount)",
        "top3": "Top 3 guesses for the amount",
        "auth_title": "Experimental unusual-photo check",
        "auth_ok": "This photo looks consistent with the genuine notes the system was trained on. "
                   "This is NOT proof that the note is genuine.",
        "auth_unusual": "This photo looks UNUSUAL compared with the training notes. It could be a poor photo, "
                        "something that is not a note, or a counterfeit. Verify by hand or at a bank.",
        "auth_note": "Built from genuine notes only, so it cannot reliably detect good counterfeits.",
        "tips_title": "To check if a note is genuine, verify these by hand",
        "tips": [
            "Hold against light: watermark of Mahatma Gandhi and electrotype mark.",
            "Security thread: colour changes when you tilt the note.",
            "See-through register: the denomination numeral matches from both sides.",
            "Feel the raised print on the Gandhi portrait and Ashoka Pillar emblem.",
            "Micro-lettering: 'RBI' and the denomination are visible under a magnifier.",
        ],
        "lang_code": "en",
    },
    "Tamil": {
        "found": lambda info: f"இது ₹{info['value']} நோட்டு போல் தெரிகிறது.",
        "imitation": lambda info: f"இது போலி (விளையாட்டு / பாவனை) ₹{info['value']} நோட்டு போல் தெரிகிறது. "
                                  "இது உண்மையான பணம் அல்ல.",
        "no_imitation": lambda p: f"போலி நோட்டுக்கான அறிகுறி எதுவும் கண்டறியப்படவில்லை (போலி மதிப்பெண் {p}%). "
                                  "இது நோட்டு உண்மையானது என்பதற்கான சான்று அல்ல.",
        "conf": "நம்பகத்தன்மை",
        "imit_score": "போலி மதிப்பெண்",
        "unsure": "மதிப்பு குறித்து மாதிரிக்கு உறுதியில்லை. முழு நோட்டும் தெரியும்படி, நல்ல வெளிச்சத்தில் தெளிவாகப் படம் எடுக்கவும்.",
        "voice": lambda info, c: f"இது {info['ta']} நோட்டு போல் தெரிகிறது. நம்பகத்தன்மை {c} சதவீதம்.",
        "voice_imitation": lambda info: f"எச்சரிக்கை. இது போலி {info['ta']} நோட்டு போல் தெரிகிறது, உண்மையான பணம் அல்ல.",
        "voice_unsure": "எனக்கு உறுதியாகத் தெரியவில்லை. தெளிவான புகைப்படம் எடுத்து மீண்டும் முயற்சிக்கவும்.",
        "voice_unusual": " கையால் அல்லது வங்கியில் சரிபார்க்கவும்.",
        "cam_caption": "Grad-CAM: மதிப்பைக் கணிக்க மாதிரி கவனித்த பகுதிகள்",
        "top3": "மதிப்புக்கான முதல் 3 கணிப்புகள்",
        "auth_title": "சோதனை முறை: வழக்கத்திற்கு மாறான படம் சரிபார்ப்பு",
        "auth_ok": "இந்தப் படம், மாதிரி கற்ற உண்மையான நோட்டுகளுடன் ஒத்துப்போகிறது. "
                   "இது நோட்டு உண்மையானது என்பதற்கான சான்று அல்ல.",
        "auth_unusual": "இந்தப் படம் பயிற்சி நோட்டுகளிலிருந்து வேறுபடுகிறது. மோசமான படம், நோட்டு அல்லாத படம் "
                        "அல்லது போலி நோட்டாக இருக்கலாம். கையால் அல்லது வங்கியில் சரிபார்க்கவும்.",
        "auth_note": "உண்மையான நோட்டுகளை மட்டும் கொண்டு உருவாக்கியதால், நல்ல போலி நோட்டுகளை நம்பகமாகக் கண்டறிய முடியாது.",
        "tips_title": "நோட்டு உண்மையானதா என்று கையால் சரிபார்க்க",
        "tips": [
            "வெளிச்சத்தில் பிடித்து பாருங்கள்: காந்தியின் நீர்க்குறி (watermark) தெரிய வேண்டும்.",
            "பாதுகாப்பு நூல்: நோட்டை சாய்த்தால் நிறம் மாறும்.",
            "இரு பக்கமும் உள்ள எண் வெளிச்சத்தில் சரியாகப் பொருந்த வேண்டும்.",
            "காந்தி படம் மற்றும் அசோக தூண் சின்னம் தொட்டுப் பார்த்தால் உயர்ந்து இருக்கும்.",
            "நுண்ணிய எழுத்துகள்: பூதக்கண்ணாடியில் 'RBI' மற்றும் மதிப்பு தெரியும்.",
        ],
        "lang_code": "ta",
    },
}


def speak(text, lang_code):
    """Text to speech using gTTS (needs internet). Returns mp3 bytes or None."""
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=text, lang=lang_code).write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


# ---------------- UI ----------------
init_db()
st.title("💵 NoteCheck")
st.caption("Indian currency note amount recognition and imitation (play-money) note detection, "
           "with explainable AI (Grad-CAM) and English / Tamil voice output. "
           "This is a screening aid, not a replacement for bank verification.")

language = st.sidebar.radio("Language / மொழி", ["English", "Tamil"])
T = TEXT[language]
page = st.sidebar.radio("Menu", ["Check a note", "Scan history"])
imit_threshold = st.sidebar.slider(
    "Imitation sensitivity limit", 0.10, 0.90, 0.40, 0.05,
    help="A note is flagged as an imitation when its imitation score is above this limit. "
         "Lower = flags more notes. Raise it if real notes get flagged.")
strictness = st.sidebar.slider(
    "Unusual-photo check limit", 1.0, 4.0, 1.5, 0.1,
    help="A photo is flagged UNUSUAL when its difference score is above this limit. "
         "If your own genuine-note photos get flagged, raise it.")

if page == "Check a note":
    try:
        model, grad_model, feat_model, names, ref, base_thr, auth_model = load_model()
    except Exception:
        st.error("Model files not found. Put note_model.keras and class_names.json "
                 "in this folder (created by train.py).")
        st.stop()

    file = st.file_uploader("Upload a note photo", type=["jpg", "jpeg", "png"])
    if file:
        img = Image.open(file)
        rgb, batch = preprocess(img)

        # ---- amount: best of the 7 denominations ----
        probs = model.predict(batch, verbose=0)[0]
        den_idx = [i for i, n in enumerate(names) if n != IMITATION]
        den_probs = probs[den_idx] / (probs[den_idx].sum() + 1e-9)
        den_order = np.argsort(den_probs)[::-1]
        top = den_idx[int(den_order[0])]            # index inside `names`
        top_name = names[top]
        info = note_info(top_name)
        confidence = round(float(den_probs[den_order[0]]) * 100, 1)

        # ---- real or imitation ----
        if auth_model is not None:
            p_imit = float(auth_model.predict(batch, verbose=0)[0][0])
        elif IMITATION in names:
            p_imit = float(probs[names.index(IMITATION)])
        else:
            p_imit = 0.0
        is_imitation = p_imit >= imit_threshold
        imit_pct = round(p_imit * 100, 1)

        col1, col2 = st.columns(2)
        col1.image(rgb, caption="Uploaded note")
        cam = gradcam(grad_model, batch, top)
        col2.image(overlay(rgb, cam), caption=T["cam_caption"])

        unsure = confidence < UNSURE_BELOW
        if is_imitation:
            st.error(f"{T['imitation'](info)}  {T['imit_score']}: {imit_pct}%")
        else:
            st.success(f"{T['found'](info)}  {T['conf']}: {confidence}%")
            st.info(T["no_imitation"](imit_pct))
            if unsure:
                st.warning(T["unsure"])
        if auth_model is None and IMITATION not in names:
            st.caption("Imitation check is off. Run  python train_authenticity.py  to turn it on.")

        # ---- experimental unusual-photo check (genuine notes only) ----
        unusual = False
        ratio = None
        if (not is_imitation) and ref is not None and base_thr:
            ratio = difference_score(feat_model, batch, ref) / base_thr
            unusual = ratio > strictness

        if is_imitation:
            voice_text = T["voice_imitation"](info)
        elif unsure:
            voice_text = T["voice_unsure"]
        else:
            voice_text = T["voice"](info, int(confidence))
        if unusual:
            voice_text += T["voice_unusual"]
        audio = speak(voice_text, T["lang_code"])
        if audio:
            st.audio(audio, format="audio/mp3")
        else:
            st.caption("Voice output needs an internet connection.")

        if not is_imitation:
            st.subheader(T["auth_title"])
            if ratio is None:
                st.caption("Run  python build_reference.py  to enable this check.")
            else:
                if unusual:
                    st.warning(T["auth_unusual"])
                else:
                    st.info(T["auth_ok"])
                st.caption(f"Difference score: {ratio:.2f} (flagged above {strictness:.1f}). {T['auth_note']}")

        st.subheader(T["top3"])
        rows = [(note_label(names[den_idx[int(j)]]), round(float(den_probs[int(j)]) * 100, 1))
                for j in den_order[:3]]
        chart_df = pd.DataFrame(rows, columns=["Note", "Confidence %"]).set_index("Note")
        st.bar_chart(chart_df)

        st.subheader(T["tips_title"])
        for tip in T["tips"]:
            st.write("• " + tip)

        if is_imitation:
            result_text = f"IMITATION ₹{info['value']}"
            saved_conf = imit_pct
        else:
            result_text = f"₹{info['value']}" + (" | unusual" if unusual else "")
            saved_conf = confidence
        save_scan(file.name, result_text, saved_conf)

else:
    st.subheader("Scan history")
    df = load_history()
    if df.empty:
        st.info("No scans yet.")
    else:
        st.dataframe(df)
        st.download_button("Download CSV", df.to_csv(index=False), "scan_history.csv")
