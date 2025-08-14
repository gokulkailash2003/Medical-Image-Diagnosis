import os
import logging
import numpy as np
import cv2
from PIL import Image
import pydicom

logger = logging.getLogger(__name__)

def preprocess_image(image_path, scan_type):
    """
    Preprocess the medical image for the deep learning model.
    Matches the preprocessing used during training.
    
    Args:
        image_path (str): Path to the image file
        scan_type (str): Type of scan ('mri' or 'ct')
    
    Returns:
        numpy.ndarray: Preprocessed image ready for model input
    """
    try:
        logger.info(f"Preprocessing {scan_type} image: {image_path}")
        
        # Load the image based on file extension
        if image_path.lower().endswith(('.jpg', '.jpeg', '.png')):
            image = load_regular_image(image_path)
        elif image_path.lower().endswith('.dcm'):
            image = load_dicom_image(image_path)
        else:
            raise ValueError(f"Unsupported file format: {os.path.splitext(image_path)[1]}")
        
        # Convert to RGB if grayscale
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif len(image.shape) == 3 and image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
        # Resize image to match training input size
        image = cv2.resize(image, (224, 224))
        
        # Convert to grayscale then back to RGB to match training preprocessing
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Basic contrast adjustment
        if scan_type.lower() == 'ct':
            # For CT, apply histogram equalization
            gray = cv2.equalizeHist(gray)
        else:
            # For MRI, apply CLAHE for better contrast
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            gray = clahe.apply(gray)
        
        # Convert back to RGB
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        
        # Normalize pixel values to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        logger.info(f"Preprocessed image shape: {image.shape}, value range: [{image.min():.3f}, {image.max():.3f}]")
        return image
        
    except Exception as e:
        logger.exception(f"Error preprocessing image: {str(e)}")
        return np.zeros((224, 224, 3), dtype=np.float32)

def load_regular_image(image_path):
    """
    Load a regular image file (JPEG, PNG).
    
    Args:
        image_path (str): Path to the image file
    
    Returns:
        numpy.ndarray: Loaded image
    """
    # Read image using OpenCV
    image = cv2.imread(image_path)
    
    # Convert from BGR to RGB
    if image is not None:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        # If OpenCV fails, try with PIL
        pil_image = Image.open(image_path)
        image = np.array(pil_image)
    
    return image

def load_dicom_image(dicom_path):
    """
    Load a DICOM medical image file.
    
    Args:
        dicom_path (str): Path to the DICOM file
    
    Returns:
        numpy.ndarray: Loaded image
    """
    try:
        # Read the DICOM file
        dicom = pydicom.dcmread(dicom_path)
        
        # Get pixel array
        image = dicom.pixel_array
        
        # Apply window center and width if available
        if hasattr(dicom, 'WindowCenter') and hasattr(dicom, 'WindowWidth'):
            center = dicom.WindowCenter
            width = dicom.WindowWidth
            
            # Handle multiple window center/width values
            if isinstance(center, pydicom.multival.MultiValue):
                center = center[0]
            if isinstance(width, pydicom.multival.MultiValue):
                width = width[0]
            
            image = apply_windowing(image, center, width)
        
        # Convert to uint8 for further processing
        if image.dtype != np.uint8:
            # Normalize to 0-255
            image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
        
        return image
    
    except Exception as e:
        logger.exception(f"Error loading DICOM image: {str(e)}")
        raise

def apply_windowing(image, center, width):
    """
    Apply windowing to DICOM image.
    
    Args:
        image (numpy.ndarray): Input image
        center (float): Window center
        width (float): Window width
    
    Returns:
        numpy.ndarray: Windowed image
    """
    min_value = center - width // 2
    max_value = center + width // 2
    
    windowed = np.clip(image, min_value, max_value)
    
    return windowed

def preprocess_mri(image):
    """
    Apply MRI-specific preprocessing.
    
    Args:
        image (numpy.ndarray): Input image
    
    Returns:
        numpy.ndarray: Preprocessed image
    """
    # Convert to grayscale if RGB
    if len(image.shape) == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Apply contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(image.astype(np.uint8))
    
    # Apply noise reduction
    denoised = cv2.GaussianBlur(enhanced, (5, 5), 0)
    
    # Expand dimensions if grayscale
    if len(denoised.shape) == 2:
        denoised = np.expand_dims(denoised, axis=2)
    
    return denoised

def preprocess_ct(image):
    """
    Apply CT-specific preprocessing.
    
    Args:
        image (numpy.ndarray): Input image
    
    Returns:
        numpy.ndarray: Preprocessed image
    """
    # Convert to grayscale if RGB
    if len(image.shape) == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Apply histogram equalization
    equalized = cv2.equalizeHist(image.astype(np.uint8))
    
    # Apply edge enhancement
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    sharpened = cv2.filter2D(equalized, -1, kernel)
    
    # Apply median filter to reduce noise
    filtered = cv2.medianBlur(sharpened, 3)
    
    # Expand dimensions if grayscale
    if len(filtered.shape) == 2:
        filtered = np.expand_dims(filtered, axis=2)
    
    return filtered
