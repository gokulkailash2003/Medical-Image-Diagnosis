import tensorflow as tf

def preprocess_medical_image(image):
    """
    Common preprocessing function used in both training and prediction.
    Ensures consistent preprocessing across all pipelines.
    
    Args:
        image: A tensor or numpy array with shape [..., height, width, channels]
    
    Returns:
        A preprocessed image tensor with values in [0,1] and 3 channels (RGB)
    """
    # Cast to float32 and normalize
    image = tf.cast(image, tf.float32)
    if tf.reduce_max(image) > 1.0:
        image = image / 255.0
        
    # Resize while preserving aspect ratio
    target_size = [224, 224]
    image = tf.image.resize(image, target_size, method='bilinear')
    
    # Ensure 3 channels
    if image.shape[-1] == 1:
        image = tf.image.grayscale_to_rgb(image)
        
    # Clip values to [0,1] range
    image = tf.clip_by_value(image, 0.0, 1.0)
    
    return image
