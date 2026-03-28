#!/usr/bin/env python3

import csv
from pathlib import Path

# Define categories
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
ANNOTATION_EXTS = {".json", ".csv", ".xml", ".txt"}

def get_category(ext):
    if ext in IMAGE_EXTS:
        return "image"
    elif ext in VIDEO_EXTS:
        return "video"
    elif ext in ANNOTATION_EXTS:
        return "annotation"
    else:
        return "other"

def generate_manifest(dataset_path, output_file="manifest.csv"):
    dataset_path = Path(dataset_path)
    rows = []

    for file in dataset_path.rglob("*"):
        if file.is_file():
            ext = file.suffix.lower() if file.suffix else "no_ext"
            size_bytes = file.stat().st_size

            rows.append({
                "file_type": ext,
                "category": get_category(ext),
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "full_path": str(file.resolve())
            })

    # Write CSV
    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file_type", "category", "size_bytes", "size_mb", "full_path"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ Done. Total files: {len(rows)}")
    print(f"📄 Saved to: {output_file}")


if __name__ == "__main__":
    path = input("Dataset path: ").strip()
    generate_manifest(path)