import os
import logging
import numpy as np
import cv2
from PIL import Image
import pydicom

logger = logging.getLogger(__name__)

def load_and_prepare_image(image_path, target_size=(224, 224)):
    """
    Load an image file (regular or DICOM) and prepare it for display and analysis.
    
    Args:
        image_path (str): Path to the image file
        target_size (tuple): Size to resize the image to
    
    Returns:
        numpy.ndarray: Processed image
    """
    try:
        # Determine file type
        file_ext = os.path.splitext(image_path)[1].lower()
        
        # Load image based on file type
        if file_ext in ['.jpg', '.jpeg', '.png']:
            return load_regular_image(image_path, target_size)
        elif file_ext == '.dcm':
            return load_dicom_image(image_path, target_size)
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
    
    except Exception as e:
        logger.exception(f"Error loading image: {str(e)}")
        # Return a black image as fallback
        return np.zeros((*target_size, 3), dtype=np.uint8)

def load_regular_image(image_path, target_size):
    """
    Load and prepare a regular image file (JPEG, PNG).
    
    Args:
        image_path (str): Path to the image file
        target_size (tuple): Size to resize the image to
    
    Returns:
        numpy.ndarray: Processed image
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
    
    # Resize image
    if image.shape[:2] != target_size:
        image = cv2.resize(image, target_size)
    
    return image

def load_dicom_image(dicom_path, target_size):
    """
    Load and prepare a DICOM medical image file.
    
    Args:
        dicom_path (str): Path to the DICOM file
        target_size (tuple): Size to resize the image to
    
    Returns:
        numpy.ndarray: Processed image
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
        
        # Convert to uint8 for display
        if image.dtype != np.uint8:
            # Normalize to 0-255
            image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
        
        # Resize image
        if image.shape[:2] != target_size:
            image = cv2.resize(image, target_size)
        
        # If grayscale, convert to RGB for consistent display
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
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
    windowed = ((windowed - min_value) / (max_value - min_value) * 255).astype(np.uint8)
    
    return windowed

def enhance_medical_image(image, enhancement_type='default'):
    """
    Enhance a medical image for better visualization.
    
    Args:
        image (numpy.ndarray): Input image
        enhancement_type (str): Type of enhancement to apply
            - 'default': Standard enhancement
            - 'contrast': Contrast enhancement
            - 'edge': Edge enhancement
    
    Returns:
        numpy.ndarray: Enhanced image
    """
    # Convert to grayscale if RGB
    if len(image.shape) == 3 and image.shape[2] == 3:
        grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        grayscale = image.copy()
    
    if enhancement_type == 'contrast':
        # Apply CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(grayscale)
    
    elif enhancement_type == 'edge':
        # Apply edge enhancement
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        enhanced = cv2.filter2D(grayscale, -1, kernel)
    
    else:  # default
        # Apply histogram equalization
        enhanced = cv2.equalizeHist(grayscale)
    
    # Convert back to RGB if input was RGB
    if len(image.shape) == 3 and image.shape[2] == 3:
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        return enhanced_rgb
    
    return enhanced
