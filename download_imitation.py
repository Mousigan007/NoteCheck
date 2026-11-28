"""
NoteCheck - downloads play-money (imitation) note images for training.

Saves them into  notes_dataset/ImitationNote

Install once (with (venv) active):   pip install icrawler
Run:                                  python download_imitation.py

AFTER it finishes: open the folder, look at the pictures, and DELETE any that are
not play-money notes (real notes, people, text, cartoons, etc.). Keep at least 25.
For study use only.
"""
import os

from icrawler.builtin import BingImageCrawler

OUT = os.path.join("notes_dataset", "ImitationNote")
os.makedirs(OUT, exist_ok=True)

QUERIES = [
    "children bank of india note 500",
    "churan note dummy currency india",
    "dummy currency notes india toy",
    "nakli note 100 children bank of india",
    "children bank of india 2000 note",
    "toy play money indian rupees notes",
]
PER_QUERY = 12

for q in QUERIES:
    print("Searching:", q)
    crawler = BingImageCrawler(
        storage={"root_dir": OUT},
        feeder_threads=1, parser_threads=1, downloader_threads=2)
    crawler.crawl(keyword=q, max_num=PER_QUERY, min_size=(200, 200), file_idx_offset="auto")

count = len([n for n in os.listdir(OUT) if os.path.isfile(os.path.join(OUT, n))])
print("Done. Images in", OUT, ":", count)
print("Now open the folder and delete anything that is not a play-money note.")
