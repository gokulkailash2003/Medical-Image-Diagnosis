import sys
import os
import logging
import numpy as np
from PIL import Image
from utils.preprocessing import preprocess_image
from models import auto_detect_and_predict, predict
from utils.common_preprocessing import preprocess_medical_image  # Ensure consistent preprocessing

# Set up logging to console and file
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("backend_logs.log"),
        logging.StreamHandler()
    ]
)

def test_predict_on_training_image():
    # Path to a sample training image (update this path as needed)
    image_path = os.path.join(os.path.dirname(__file__), 'uploads', '1_0_30.jpg')
    image = np.array(Image.open(image_path).resize((224, 224)))
    print(f"Loaded image shape: {image.shape}, dtype: {image.dtype}, min: {image.min()}, max: {image.max()}")
    if image.ndim == 2:
        image = np.stack([image]*3, axis=-1)
    elif image.shape[-1] == 1:
        image = np.concatenate([image]*3, axis=-1)
    # --- Consistent preprocessing ---
    image = preprocess_medical_image(image).numpy()  # Use the same preprocessing as training
    print(f"Preprocessed image shape: {image.shape}, dtype: {image.dtype}, min: {image.min()}, max: {image.max()}")
    print(f"Sample pixel values: {image.flatten()[:10]}")
    # Predict for Alzheimer's Disease
    prob, pred_class = predict('mri', "Alzheimer's Disease", image)
    print(f"Prediction for Alzheimer's Disease: prob={prob:.4f}, class={pred_class}")
    # Predict for Normal Brain Structure
    prob, pred_class = predict('mri', "Normal Brain Structure", image)
    print(f"Prediction for Normal Brain Structure: prob={prob:.4f}, class={pred_class}")

if __name__ == "__main__":
    image_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads", "1_0_30.jpg")  # Absolute path
    scan_type = "mri"
    if not os.path.exists(image_path):
        print(f"Image file not found: {image_path}")
        sys.exit(1)
    # --- Consistent preprocessing ---
    image = np.array(Image.open(image_path).resize((224, 224)))
    print(f"Loaded image shape: {image.shape}, dtype: {image.dtype}, min: {image.min()}, max: {image.max()}")
    if image.ndim == 2:
        image = np.stack([image]*3, axis=-1)
    elif image.shape[-1] == 1:
        image = np.concatenate([image]*3, axis=-1)
    preprocessed = preprocess_medical_image(image).numpy()
    print(f"Preprocessed image shape: {preprocessed.shape}, dtype: {preprocessed.dtype}, min: {preprocessed.min()}, max: {preprocessed.max()}")
    print(f"Sample pixel values: {preprocessed.flatten()[:10]}")
    # Run prediction
    result = auto_detect_and_predict(scan_type, preprocessed)
    print("Prediction result:", result)
    test_predict_on_training_image()
