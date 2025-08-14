import os
import shutil

def create_binary_dataset(source_base, disease_name, temp_base):
    disease_src = os.path.join(source_base, disease_name, disease_name)
    pos_dst = os.path.join(temp_base, disease_name)
    neg_dst = os.path.join(temp_base, f"Not_{disease_name}")
    os.makedirs(pos_dst, exist_ok=True)
    os.makedirs(neg_dst, exist_ok=True)
    # Copy positive samples
    for fname in os.listdir(disease_src):
        src_path = os.path.join(disease_src, fname)
        if os.path.isfile(src_path):
            shutil.copy2(src_path, os.path.join(pos_dst, fname))
    # Copy negative samples (all other diseases)
    for other in os.listdir(source_base):
        if other == disease_name:
            continue
        other_src = os.path.join(source_base, other, other)
        if os.path.isdir(other_src):
            for fname in os.listdir(other_src):
                src_path = os.path.join(other_src, fname)
                if os.path.isfile(src_path):
                    shutil.copy2(src_path, os.path.join(neg_dst, f"{other}_{fname}"))

if __name__ == "__main__":
    # Example usage for MRI
    mri_base = r"backend/sample_data/mri_dataset"
    temp_base = r"backend/sample_data/temp_binary_data"
    os.makedirs(temp_base, exist_ok=True)
    for disease in os.listdir(mri_base):
        if os.path.isdir(os.path.join(mri_base, disease)):
            print(f"Creating binary dataset for {disease}...")
            create_binary_dataset(mri_base, disease, os.path.join(temp_base, disease))
    print("Binary datasets created in backend/sample_data/temp_binary_data/<Disease>/...")
