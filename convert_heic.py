"""
convert_heic.py
===============
Converts HEIC images in BOTH dataset folders to JPG.
Run ONCE before training.

Usage:
    python convert_heic.py
"""

import os
from pillow_heif import register_heif_opener
from PIL import Image

register_heif_opener()

DIRS = ["dataset_vowels", "dataset_consonants"]
total_converted = 0
total_failed    = 0

for dataset_dir in DIRS:
    if not os.path.isdir(dataset_dir):
        print(f"[SKIP] '{dataset_dir}' not found")
        continue

    print(f"\nScanning '{dataset_dir}'...")
    for folder_name in sorted(os.listdir(dataset_dir)):
        folder_path = os.path.join(dataset_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue

        heic_files = [f for f in os.listdir(folder_path)
                      if f.upper().endswith(".HEIC")]
        if not heic_files:
            continue

        print(f"  [{folder_name}] Converting {len(heic_files)} HEIC files...")
        converted = 0
        for fname in heic_files:
            heic_path = os.path.join(folder_path, fname)
            jpg_path  = os.path.join(folder_path,
                                      os.path.splitext(fname)[0] + ".jpg")
            if os.path.exists(jpg_path):
                converted += 1
                continue
            try:
                Image.open(heic_path).convert("RGB").save(
                    jpg_path, "JPEG", quality=95
                )
                converted += 1
            except Exception as e:
                print(f"    FAILED: {fname} → {e}")
                total_failed += 1

        print(f"  [{folder_name}] ✅ {converted}/{len(heic_files)} done")
        total_converted += converted

print(f"\nDone! Converted: {total_converted} | Failed: {total_failed}")
print("Now run: python mirror_dataset.py")
