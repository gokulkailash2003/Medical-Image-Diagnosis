import h5py
import numpy as np

def examine_h5_file(file_path):
    print(f"\nExamining H5 file: {file_path}\n")
    
    with h5py.File(file_path, 'r') as f:
        # Print file attributes
        print("File attributes:")
        for key in f.attrs.keys():
            print(f"  {key}: {f.attrs[key]}")
        
        # Print detailed structure with shapes and data samples
        def print_structure(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"\nDataset: {name}")
                print(f"  Shape: {obj.shape}")
                print(f"  Type: {obj.dtype}")
                
                # Print sample data for small datasets or first few elements of large ones
                try:
                    if len(obj.shape) == 0:
                        print(f"  Value: {obj[()]}")
                    elif np.prod(obj.shape) < 10:
                        print(f"  Data: {obj[:]}")
                    else:
                        print("  First few values:", obj[0:2])
                except:
                    print("  [Unable to read data]")
                    
                # Print dataset attributes if any
                if len(obj.attrs) > 0:
                    print("  Attributes:")
                    for key, val in obj.attrs.items():
                        print(f"    {key}: {val}")
                        
            elif isinstance(obj, h5py.Group):
                print(f"\nGroup: {name}")
                if len(obj.attrs) > 0:
                    print("  Attributes:")
                    for key, val in obj.attrs.items():
                        print(f"    {key}: {val}")
        
        print("\nFile structure:")
        f.visititems(print_structure)
          # Print total size
        total_size = 0
        def accumulate_size(name, obj):
            nonlocal total_size
            if isinstance(obj, h5py.Dataset):
                total_size += obj.size * obj.dtype.itemsize
        
        f.visititems(accumulate_size)
        print(f"\nTotal file size: {total_size/1024/1024:.2f} MB")

if __name__ == "__main__":
    # Example usage for both models
    model_paths = [
        r"models/mri_alzheimer's_binary_model.h5",
        r"models/mri_lung_cancer_binary_model.h5"
    ]
    
    for model_path in model_paths:
        examine_h5_file(model_path)
        print("\n" + "="*80 + "\n")
