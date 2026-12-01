"""Download the official SemEval-2025 Task 9 data (CC BY-NC-SA 4.0) into data/raw/.

  python -I scripts/download_data.py
"""
import os
import urllib.request

BASE = ("https://raw.githubusercontent.com/food-hazard-detection-semeval-2025/"
        "food-hazard-detection-semeval-2025.github.io/main/data/")
FILES = {"incidents_train.csv": 12866710, "incidents_valid.csv": 1369261, "incidents_test.csv": 2538599}
out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
os.makedirs(out_dir, exist_ok=True)
for name, size in FILES.items():
    path = os.path.join(out_dir, name)
    if os.path.exists(path) and os.path.getsize(path) == size:
        print("ok (cached)", name)
        continue
    urllib.request.urlretrieve(BASE + name, path)
    got = os.path.getsize(path)
    print(("ok " if got == size else "SIZE MISMATCH ") + name, got)
