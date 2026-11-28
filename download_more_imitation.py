"""
NoteCheck - downloads MORE play-money (imitation) note photos from public product
listings (Flipkart, Amazon) into  notes_dataset/ImitationNote

Run (with (venv) active):   python download_more_imitation.py
Needs only packages you already have (requests, pillow).

AFTER it finishes: open the folder and DELETE any picture that is not a clear photo of
play-money notes. For study use only.
"""
import io
import os
import time

import requests
from PIL import Image

OUT = os.path.join("notes_dataset", "ImitationNote")
os.makedirs(OUT, exist_ok=True)
START = 100   # file numbers start here so earlier downloads are not overwritten

URLS = [
    # Flipkart: nakli notes
    "https://rukminim2.flixcart.com/image/480/640/xif0q/action-figure/3/k/h/4-nakli-note-aneep-10-original-imahfp4h9cq96y5e.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/640/xif0q/art-craft-kit/w/6/n/4-dummy-notes-aneep-original-imahfumrnjhm3uny.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/640/xif0q/action-figure/9/j/i/4-nakli-note-aneep-10-original-imahfp4hn3ywzykx.jpeg?q=80",
    # Flipkart: prank toys fake notes
    "https://rukminim2.flixcart.com/image/480/480/xif0q/gag-toy/q/x/k/prank-toys-8-nt-fake-note-nakali-note-fake-currency-moye-original-imagzqawtzxhgjnm.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/480/l1zc6fk0/shopsy-gag-toy/o/0/y/prank-toys-nakli-note-fake-currency-for-chidren-msn-original-imagdfcajfqrhhnp.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/480/l1zc6fk0/shopsy-gag-toy/t/i/y/prank-toys-nakli-note-fake-currency-for-chidren-msn-original-imagdfbteg3dhphz.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/480/kv8fbm80/gag-toy/w/k/0/prank-toys-dummy-indian-fake-currency-notes-100-units-for-each-original-imag86rzdg4swevc.jpeg?q=80",
    "https://rukminim2.flixcart.com/image/480/480/kv8fbm80/gag-toy/j/t/r/prank-toys-dummy-indian-fake-currency-notes-100-units-for-each-original-imag86rzpfkaeqay.jpeg?q=80",
    # Amazon: children bank of india combo (10, 20, 50, 100, 200, 500, 2000)
    "https://m.media-amazon.com/images/I/41AGzCX%2BCLL.jpg",
]

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/120 Safari/537.36"}

saved = 0
failed = 0
for i, url in enumerate(URLS):
    try:
        r = requests.get(url, headers=HEADERS, timeout=25)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        if min(img.size) < 150:
            raise ValueError("picture too small")
        img.save(os.path.join(OUT, "imit_%03d.jpg" % (START + i)), quality=95)
        saved += 1
        print("OK  ", START + i, url[-55:])
    except Exception as e:
        failed += 1
        print("FAIL", START + i, url[-55:], "->", e)
    time.sleep(0.5)

print("Saved:", saved, " Failed:", failed)
print("Now open the folder and delete anything that is not a clear photo of a play-money note.")
