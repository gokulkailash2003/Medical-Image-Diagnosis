import tensorflow as tf
import h5py
import numpy as np

def examine_model(model_path):
    print(f"\nExamining model: {model_path}\n")
    
    # Load the model
    model = tf.keras.models.load_model(model_path)
    
    # Print model summary
    print("Model Architecture:")
    model.summary()
    
    # Print layer weights information
    print("\nLayer Weights Statistics:")
    for layer in model.layers:
        if len(layer.weights) > 0:  # Only look at layers with weights
            print(f"\nLayer: {layer.name}")
            for w in layer.weights:
                w_np = w.numpy()
                print(f"  Weight shape: {w_np.shape}")
                print(f"  Min value: {np.min(w_np)}")
                print(f"  Max value: {np.max(w_np)}")
                print(f"  Mean value: {np.mean(w_np)}")
                print(f"  Std dev: {np.std(w_np)}")

    # Examine raw H5 file structure
    print("\nRaw H5 File Structure:")
    with h5py.File(model_path, 'r') as f:
        print("\nModel attributes:")
        for key in f.attrs.keys():
            print(f"  {key}: {f.attrs[key]}")
        
        print("\nFile structure:")
        def print_structure(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  Dataset: {name}, Shape: {obj.shape}, Type: {obj.dtype}")
            elif isinstance(obj, h5py.Group):
                print(f"  Group: {name}")
        
        f.visititems(print_structure)

if __name__ == "__main__":
    # Example usage for both models
    model_paths = [
        r"models/mri_alzheimer's_binary_model.h5",
        r"models/mri_lung_cancer_binary_model.h5"
    ]
    
    for model_path in model_paths:
        examine_model(model_path)
