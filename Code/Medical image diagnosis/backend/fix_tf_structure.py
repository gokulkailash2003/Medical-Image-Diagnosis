import os
import shutil

# Fixes directory structure for TensorFlow image_dataset_from_directory
# Moves all images in each disease folder into a subfolder with the same name as the disease

def fix_structure(base_dir):
    for disease in os.listdir(base_dir):
        disease_path = os.path.join(base_dir, disease)
        if os.path.isdir(disease_path):
            class_subdir = os.path.join(disease_path, disease)
            if not os.path.exists(class_subdir):
                os.makedirs(class_subdir)
            # Move all images into the class subdir
            for fname in os.listdir(disease_path):
                fpath = os.path.join(disease_path, fname)
                if os.path.isfile(fpath) and fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif")):
                    shutil.move(fpath, os.path.join(class_subdir, fname))

if __name__ == "__main__":
    fix_structure(r"backend/sample_data/mri_dataset")
    fix_structure(r"backend/sample_data/ct_dataset")
    print("Folder structure fixed for TensorFlow image_dataset_from_directory.")
