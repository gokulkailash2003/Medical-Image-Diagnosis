import os
from collections import defaultdict

# Set this to your dataset root (e.g., backend/sample_data/mri_dataset)
DATASET_ROOT = os.path.join(os.path.dirname(__file__), 'sample_data', 'mri_dataset')

def find_duplicate_images(dataset_root):
    image_to_classes = defaultdict(list)
    for disease in os.listdir(dataset_root):
        disease_path = os.path.join(dataset_root, disease)
        if not os.path.isdir(disease_path):
            continue
        for cls in os.listdir(disease_path):
            class_path = os.path.join(disease_path, cls)
            if not os.path.isdir(class_path):
                continue
            for fname in os.listdir(class_path):
                if not fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
                    continue
                full_path = os.path.join(class_path, fname)
                image_to_classes[fname].append((disease, cls, full_path))
    # Find duplicates
    duplicates = {k: v for k, v in image_to_classes.items() if len(v) > 1}
    if not duplicates:
        print("No duplicate images found across classes/folders.")
    else:
        print(f"Found {len(duplicates)} duplicate image filenames across folders:")
        for fname, locations in duplicates.items():
            print(f"\nImage: {fname}")
            for disease, cls, path in locations:
                print(f"  - Disease: {disease}, Class: {cls}, Path: {path}")

if __name__ == "__main__":
    find_duplicate_images(DATASET_ROOT)
