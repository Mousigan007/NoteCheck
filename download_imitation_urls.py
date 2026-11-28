"""
NoteCheck - downloads play-money (imitation) note photos from public product
listings (IndiaMART, Flipkart) into  notes_dataset/ImitationNote

Run (with (venv) active):   python download_imitation_urls.py
It only needs packages you already have (requests, pillow).

AFTER it finishes: open the folder, look at the pictures and DELETE any that are
not clear photos of play-money notes (packaging, hands, text, etc.).
For study use only.
"""
import io
import os
import time

import requests
from PIL import Image

OUT = os.path.join("notes_dataset", "ImitationNote")
os.makedirs(OUT, exist_ok=True)

URLS = [
    # ---- IndiaMART ----
    "https://3.imimg.com/data3/AM/BF/GLADMIN-122219/dummy-currency-notes-500x500.jpg",
    "https://5.imimg.com/data5/ANDROID/Default/2025/8/537703033/PJ/QA/TW/15886867/product-jpeg-500x500.jpg",
    "https://5.imimg.com/data5/ANDROID/Default/2025/9/544199149/BN/BA/QZ/20935204/product-jpeg-500x500.jpg",
    "https://5.imimg.com/data5/WA_9696/Default/2026/9/640920111/VN/VY/DY/241957092/document-500x500.jpeg",
    "https://5.imimg.com/data5/SELLER/Default/2020/12/QO/GN/SW/64268548/new-product-500x500.jpeg",
    "https://5.imimg.com/data5/SELLER/Default/2026/1/573899374/PA/AB/ZW/55226082/kids-dummy-currency-notes-500x500.jpeg",
    "https://5.imimg.com/data5/SELLER/Default/2025/12/566416865/SW/QA/AR/150429711/100-rs-dummy-currency-note-500x500.jpeg",
    "https://5.imimg.com/data5/SELLER/Default/2026/1/573895895/RQ/LX/US/55226082/500-kids-dummy-currency-notes-500x500.jpg",
    "https://5.imimg.com/data5/SELLER/Default/2026/1/573900879/ZJ/BE/TP/55226082/kids-dummy-currency-notes-500x500.jpeg",
    "https://5.imimg.com/data5/SELLER/Default/2026/1/574000186/VV/NS/LL/55226082/10-kids-dummy-currency-notes-500x500.jpg",
    "https://5.imimg.com/data5/SELLER/Default/2026/1/574007461/WW/SY/EI/55226082/20-kids-dummy-currency-notes-500x500.png",
    # ---- Flipkart: churan notes ----
    "https://rukminim2.flixcart.com/image/480/640/xif0q/learning-toy/h/r/s/indian-dummy-churan-notes-for-kids-fun-playing-total-10-x-6-60-original-imah8rk2zpk8tpxe.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/640/xif0q/learning-toy/y/q/7/indian-dummy-churan-notes-for-kids-fun-playing-total-10-x-6-60-original-imah8rk2hppdcgb2.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/640/xif0q/learning-toy/l/i/d/indian-dummy-churan-notes-for-kids-fun-playing-total-10-x-6-60-original-imah8rk2gegkyfst.jpeg?q=80",
    # ---- Flipkart: dummy 500 rupee notes ----
    "https://rukminim2.flixcart.com/image/480/640/xif0q/gag-toy/f/d/7/fun-element-toys-dummy-currency-500-rupees-duplicate-money-pack-original-imah26gufugmzxbd.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/640/xif0q/gag-toy/6/4/k/fun-element-toys-dummy-currency-500-rupees-duplicate-money-pack-original-imah26guqwphzgft.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/640/xif0q/gag-toy/s/0/n/fun-element-toys-dummy-currency-500-rupees-duplicate-money-pack-original-imah26gude5ggwrc.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/640/xif0q/gag-toy/c/e/r/fun-element-toys-dummy-currency-500-rupees-duplicate-money-pack-original-imah26gu4qdhgthw.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/640/xif0q/gag-toy/a/j/m/fun-element-toys-indian-500-rupees-duplicate-money-fake-currency-resized-original-imagy4jtgtkcfett.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/640/xif0q/gag-toy/n/z/z/fun-element-toys-indian-500-rupees-duplicate-money-fake-currency-original-imagy4jt4tuvd88v.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/640/xif0q/gag-toy/w/g/2/fun-element-toys-indian-500-rupees-duplicate-money-fake-currency-original-imagy4jtkqaz9c9v.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/640/xif0q/gag-toy/t/p/w/fun-element-toys-indian-500-rupees-duplicate-money-fake-currency-original-imagy4jt6hmgukz2.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/640/xif0q/gag-toy/u/h/h/fun-element-toys-dummy-currency-500-rupees-duplicate-money-fake-original-imahfkftnsw3uyqp.jpeg?q=80",
    # ---- Flipkart: dummy 20 rupee notes ----
    "https://rukminim2.flixcart.com/image/480/480/kbqu4cw0/gag-toy/y/b/y/dummy-currency-notes-for-kids-20-each-fake-notes-for-kids-and-original-imaftyzfxr9sgbvh.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/480/kbqu4cw0/gag-toy/y/b/y/dummy-currency-notes-for-kids-20-each-fake-notes-for-kids-and-original-imaftyzfthtxdfbe.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/480/kbqu4cw0/gag-toy/y/b/y/dummy-currency-notes-for-kids-20-each-fake-notes-for-kids-and-original-imaftyzfmvxhhukx.jpeg?q=80",
]

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/120 Safari/537.36"}

saved = 0
failed = 0
for i, url in enumerate(URLS, 1):
    try:
        r = requests.get(url, headers=HEADERS, timeout=25)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        if min(img.size) < 150:
            raise ValueError("picture too small")
        img.save(os.path.join(OUT, "imit_%03d.jpg" % i), quality=95)
        saved += 1
        print("OK  ", i, url[-55:])
    except Exception as e:
        failed += 1
        print("FAIL", i, url[-55:], "->", e)
    time.sleep(0.5)

print("Saved:", saved, " Failed:", failed)
print("Now open the folder and delete anything that is not a clear photo of a play-money note.")
