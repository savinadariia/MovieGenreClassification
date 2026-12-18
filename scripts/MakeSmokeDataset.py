"""Creates a tiny synthetic dataset for testing plumbing, not model quality.
Python 3 standard library only. Usage: python scripts/MakeSmokeDataset.py <folder>
"""
import csv
import random
import shutil
import struct
import sys
from pathlib import Path

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/smoke")
folder.mkdir(parents=True, exist_ok=True)
rng = random.Random(42)
rows = []
def bmp(path, base):
    w, h = 64, 96
    pixels = bytearray()
    for y in range(h):
        for x in range(w):
            r, g, b = [max(0, min(255, c + rng.randint(-30, 30))) for c in base]
            pixels.extend((b, g, r))
    path.write_bytes(struct.pack("<2sIHHI", b"BM", 54+len(pixels), 0, 0, 54)
        + struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(pixels), 2835, 2835, 0, 0) + pixels)

for label, base in [("Action", (220, 30, 30)), ("Comedy", (30, 220, 50)), ("Drama", (35, 40, 215))]:
    for _ in range(12):
        i = len(rows) + 1
        bmp(folder / f"{i}.bmp", base)
        rows.append([i, f"title {i}", label + "|Mystery", ""])
# exact image duplicate under new IMDb ID; repeated ID; rare class; corrupt and missing poster; missing genre
shutil.copyfile(folder / "1.bmp", folder / "100.bmp")
rows.extend([[100, "duplicate pixels", "Action", ""], [1, "duplicate id", "Action", ""]])
bmp(folder / "101.bmp", (100, 100, 100))
rows.append([101, "rare", "Western", ""])
(folder / "102.bmp").write_bytes(b"not an image")
rows.extend([[102, "corrupt", "Comedy", ""], [103, "missing image", "Drama", ""], [104, "missing genre", "", ""]])
with (folder / "MovieGenre.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["imdbId", "Title", "Genre", "Poster"])
    writer.writerows(rows)
print(folder.resolve())
