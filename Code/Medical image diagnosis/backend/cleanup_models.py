import os
import glob

# Path to the models directory
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')

# List of allowed model filename patterns (disease/scan-specific)
ALLOWED_PATTERNS = [
    '*_alzheimer*binary_model.h5',
    '*_normal_brain_structure_binary_model.h5',
    '*_tumor_binary_model.h5',
    '*_parkinson_binary_model.h5',
    '*_lung_cancer_binary_model.h5',
    '*_normal_lung_structure_binary_model.h5',
    '*_pneumonia_binary_model.h5',
    '*_stroke_binary_model.h5',
    '*_brain_hemorrhage_binary_model.h5',
    '*_skull_fracture_binary_model.h5',
]

def main():
    if not os.path.exists(MODELS_DIR):
        print(f"Models directory does not exist: {MODELS_DIR}")
        return
    # Find all .h5 files in the models directory
    all_h5_files = glob.glob(os.path.join(MODELS_DIR, '*.h5'))
    # Find all allowed files
    allowed_files = set()
    for pattern in ALLOWED_PATTERNS:
        allowed_files.update(glob.glob(os.path.join(MODELS_DIR, pattern)))
    # Files to delete: those not matching allowed patterns
    to_delete = [f for f in all_h5_files if f not in allowed_files]
    if not to_delete:
        print("No extra model files to delete.")
    else:
        for f in to_delete:
            print(f"Deleting: {f}")
            os.remove(f)
    print("Cleanup complete.")

if __name__ == "__main__":
    main()
