"""
mirror_dataset.py
=================
Creates mirrored copies in BOTH dataset folders.
Enables both left and right hand recognition.
Run ONCE after convert_heic.py, then train.

Usage:
    python mirror_dataset.py
"""

import os
import cv2
import numpy as np

DIRS = ["dataset_vowels", "dataset_consonants"]
grand_total = 0

for dataset_dir in DIRS:
    if not os.path.isdir(dataset_dir):
        print(f"[SKIP] '{dataset_dir}' not found")
        continue

    print(f"\nMirroring '{dataset_dir}'...")
    total = 0

    for folder_name in sorted(os.listdir(dataset_dir)):
        folder_path = os.path.join(dataset_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue

        files = [f for f in os.listdir(folder_path)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
                 and not f.startswith("mirror_")]

        count = 0
        for fname in files:
            raw = np.fromfile(
                os.path.join(folder_path, fname), dtype=np.uint8
            )
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                continue

            mirror_path = os.path.join(
                folder_path,
                "mirror_" + os.path.splitext(fname)[0] + ".jpg"
            )
            cv2.imencode('.jpg', cv2.flip(img, 1))[1].tofile(mirror_path)
            count += 1

        print(f"  [{folder_name}] {count} mirrored images added")
        total += count

    print(f"  Total for '{dataset_dir}': {total} images")
    grand_total += total

print(f"\nDone! {grand_total} total mirrored images created.")
print("Now run:")
print("  python train_vowels.py")
print("  python train_consonants.py")
