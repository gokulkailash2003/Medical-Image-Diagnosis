import os

# Define the root directory
root_dir = "backend/sample_data"

# Function to revert changes
def revert_changes(directory):
    for subdir, _, files in os.walk(directory):
        for file in files:
            file_path = os.path.join(subdir, file)
            # Remove .png files created during conversion
            if file.lower().endswith('.png'):
                try:
                    os.remove(file_path)
                    print(f"Removed: {file_path}")
                except Exception as e:
                    print(f"Failed to remove {file_path}: {e}")

# Run the revert function
revert_changes(root_dir)
