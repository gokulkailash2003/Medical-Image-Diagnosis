import os

# Define the root directory
root_dir = "backend/sample_data"

# Function to remove all .png files
def cleanup_png_files(directory):
    for subdir, _, files in os.walk(directory):
        for file in files:
            file_path = os.path.join(subdir, file)
            if file.lower().endswith('.png'):
                try:
                    os.remove(file_path)
                    print(f"Removed: {file_path}")
                except Exception as e:
                    print(f"Failed to remove {file_path}: {e}")

# Run the cleanup function
cleanup_png_files(root_dir)
