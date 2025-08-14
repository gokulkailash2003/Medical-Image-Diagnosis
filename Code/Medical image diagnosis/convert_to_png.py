import os
from PIL import Image

# Define the root directory
root_dir = "backend/sample_data"

# Function to convert images to PNG
def convert_to_png(directory):
    for subdir, _, files in os.walk(directory):
        for file in files:
            file_path = os.path.join(subdir, file)
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                try:
                    # Open the image
                    img = Image.open(file_path)
                    # Convert to RGB (if not already in RGB mode)
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    # Save as PNG
                    new_file_path = os.path.splitext(file_path)[0] + ".png"
                    img.save(new_file_path, "PNG")
                    print(f"Converted: {file_path} -> {new_file_path}")
                except Exception as e:
                    print(f"Failed to convert {file_path}: {e}")

# Run the conversion
convert_to_png(root_dir)
