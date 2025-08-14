import os
import logging
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model as keras_load_model # type: ignore

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("backend_logs.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

MRI_CONDITIONS = {
    0: "Alzheimer's Disease",
    1: "Normal Brain Structure",
    2: "Brain Tumor",
    3: "Parkinson's Disease",
    4: "Lung Cancer",
    5: "Normal Lung Structure"
}

CT_CONDITIONS = {
    0: "Normal Structure",
    1: "Pneumonia",
    2: "Stroke",
    3: "Brain Hemorrhage",
    4: "Skull Fracture",
    5: "Normal Lung Structure"
}

# Dictionary mapping condition names to filename parts
CONDITION_TO_FILENAME = {
    "Alzheimer's Disease": "alzheimer's",  # file is mri_alzheimer's_binary_model.h5
    "Normal Brain Structure": "normal_brain_structure",
    "Brain Tumor": "tumor",  # file is mri_tumor_binary_model.h5
    "Parkinson's Disease": "parkinson's",
    "Lung Cancer": "lung_cancer",
    "Normal Lung Structure": "normal_lung_structure",
    # CT conditions
    "Normal Structure": "normal_brain_structure",  # file is ct_normal_brain_structure_binary_model.h5
    "Pneumonia": "pneumonia",
    "Stroke": "stroke",
    "Brain Hemorrhage": "brain_hemorrhage",
    "Skull Fracture": "skull_fracture",
    "Normal Lung Structure": "normal_lung_structure",  # <-- Added for CT
}

def get_model_path(scan_type, disease_name):
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    # Always use the mapping; if not found, raise error to avoid fallback bugs
    if disease_name not in CONDITION_TO_FILENAME:
        raise ValueError(f"Disease name '{disease_name}' not found in CONDITION_TO_FILENAME mapping. Please update the mapping.")
    filename_part = CONDITION_TO_FILENAME[disease_name]
    model_filename = f"{scan_type}_{filename_part}_binary_model.h5"
    model_path = os.path.join(models_dir, model_filename)
    logger.info(f"Looking for model at path: {model_path}")
    return model_path

def load_real_model(scan_type, disease_name):
    model_path = get_model_path(scan_type, disease_name)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return keras_load_model(model_path)

def predict(scan_type, disease_name, image):
    """
    Predict using the real trained model for the given scan type and disease.
    Args:
        scan_type (str): 'mri' or 'ct'
        disease_name (str): Disease name as in the folder/model filename
        image (numpy.ndarray): Preprocessed image (shape: (H, W, C) or (1, H, W, C))
    Returns:
        tuple: (probability, predicted_class)
    """
    try:
        model_path = get_model_path(scan_type, disease_name)
        logger.info(f"Loading model from: {model_path}")
        model = load_real_model(scan_type, disease_name)

        # Handle grayscale images by converting to RGB
        if len(image.shape) == 2:
            logger.info("Input image is grayscale. Converting to RGB.")
            image = np.stack([image]*3, axis=-1)
        elif len(image.shape) == 3 and image.shape[-1] == 1:
            logger.info("Input image has 1 channel. Converting to RGB.")
            image = np.concatenate([image]*3, axis=-1)

        # Validate input shape
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        logger.info(f"Input image shape before model: {image.shape}, dtype: {image.dtype}, min: {np.min(image):.4f}, max: {np.max(image):.4f}")

        if image.shape[1:] != (224, 224, 3):
            raise ValueError(f"Expected image shape (224, 224, 3), got {image.shape[1:]}")

        # Do NOT preprocess again! Assume already preprocessed.
        preprocessed = image
        logger.info(f"Preprocessed image shape: {preprocessed.shape}, dtype: {preprocessed.dtype}, min: {np.min(preprocessed):.4f}, max: {np.max(preprocessed):.4f}")

        # Make prediction
        prediction = model.predict(preprocessed, verbose=0)[0]
        logger.info(f"Raw model prediction output: {prediction}")
        logger.info(f"Disease name being checked: {disease_name}")
        logger.info(f"Model input shape: {preprocessed.shape}")
        logger.info(f"Model output shape: {prediction.shape if isinstance(prediction, np.ndarray) else 'scalar'}")

        # Get disease-specific threshold
        # Use threshold=0.05 for Alzheimer's Disease to match training evaluation, else 0.5
        if scan_type.lower() == 'mri' and disease_name.lower() in ["alzheimer's disease", "alzheimer's"]:
            threshold = 0.05
        else:
            threshold = 0.5
        logger.info(f"Using threshold {threshold} for {disease_name}")

        # For binary classification
        if isinstance(prediction, np.ndarray) and len(prediction) == 1:
            prob = float(prediction[0])
            predicted_class = 1 if prob >= threshold else 0
        # For multi-class classification
        else:
            prob = float(np.max(prediction))
            predicted_class = int(np.argmax(prediction))

        logger.info(f"Prediction for {scan_type} - {disease_name}: probability={prob:.4f}, class={predicted_class}")
        return prob, predicted_class

    except FileNotFoundError as e:
        logger.error(f"Model file not found for {scan_type} - {disease_name}: {str(e)}")
        print(f"[ERROR] Model file not found for {scan_type} - {disease_name}: {str(e)}")
        return 0.0, -1
    except ValueError as e:
        logger.error(f"Invalid input or preprocessing error for {scan_type} - {disease_name}: {str(e)}")
        print(f"[ERROR] Invalid input or preprocessing error for {scan_type} - {disease_name}: {str(e)}")
        return 0.0, -1
    except Exception as e:
        logger.exception(f"Unexpected error making prediction for {scan_type} - {disease_name}: {str(e)}")
        print(f"[ERROR] Unexpected error making prediction for {scan_type} - {disease_name}: {str(e)}")
        return 0.0, -1

def auto_detect_and_predict(scan_type, image):
    """
    Automatically detect the most probable disease for the given scan type and image.
    Args:
        scan_type (str): 'mri' or 'ct'
        image (numpy.ndarray): Preprocessed image (shape: (H, W, C) or (1, H, W, C))
    Returns:
        dict: { 'disease': str or None, 'probability': float, 'predicted_class': int, 'message': str, 'all_results': dict }
    """
    if scan_type.lower() == 'mri':
        conditions = MRI_CONDITIONS.values()
    elif scan_type.lower() == 'ct':
        conditions = CT_CONDITIONS.values()
    else:
        logger.error(f"Unknown scan type: {scan_type}")
        return {'disease': None, 'probability': 0.0, 'predicted_class': -1, 'message': 'Unknown scan type', 'all_results': {}}

    best_result = None
    all_results = {}
    for disease_name in conditions:
        prob, pred_class = predict(scan_type, disease_name, image)
        logger.info(f"Auto-detect: {disease_name} => prob={prob:.4f}, class={pred_class}")
        all_results[disease_name] = {'probability': prob, 'predicted_class': pred_class}
        if pred_class == 1:
            if best_result is None or prob > best_result['probability']:
                best_result = {'disease': disease_name, 'probability': prob, 'predicted_class': pred_class}
    if best_result is not None:
        best_result['message'] = f"Detected: {best_result['disease']}"
        best_result['all_results'] = all_results
        return best_result
    else:
        return {'disease': None, 'probability': 0.0, 'predicted_class': 0, 'message': 'No disease detected', 'all_results': all_results}
