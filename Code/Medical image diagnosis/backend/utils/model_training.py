import os
import logging
import json
import uuid
import threading
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout # type: ignore
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint # type: ignore
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, Dropout, Flatten, BatchNormalization, Input
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from utils.common_preprocessing import preprocess_medical_image
from sklearn.utils.class_weight import compute_class_weight

# Configure logging
logger = logging.getLogger(__name__)

# Dictionary to store training job statuses
training_jobs = {}

def start_training_job(image_dirs, config_str):
    """
    Start a model training job in the main thread to display training progress.

    Args:
        image_dirs (list): List of paths to directories containing image datasets for different diseases
        config_str (str): JSON string with configuration parameters

    Returns:
        str: Job ID for tracking the training job
    """
    try:
        # Parse configuration
        config = json.loads(config_str)
        
        # Check if models already exist
        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
        
        # For each disease directory
        for image_dir in image_dirs:
            scan_type = "mri" if "mri" in image_dir.lower() else "ct"
            disease_folders = [d for d in os.listdir(image_dir) if os.path.isdir(os.path.join(image_dir, d))]
            
            for disease in disease_folders:
                model_filename = f"{scan_type}_{disease.replace(' ', '_').lower()}_binary_model.h5"
                model_path = os.path.join(models_dir, model_filename)
                # Skip training if model already exists
                if os.path.exists(model_path):
                    logger.info(f"[SKIP] Model already exists for {scan_type.upper()} - {disease}: {model_path}. Skipping training.")
                    continue
                # Always retrain: remove old model if exists (should not be needed now)
                # if os.path.exists(model_path):
                #     logger.info(f"[CLEANUP] Removing old model for {scan_type.upper()} - {disease}: {model_path}")
                #     os.remove(model_path)

        # Generate a unique job ID for new training
        job_id = str(uuid.uuid4())
        logger.info(f"Generated Job ID: {job_id}")

        # Initialize job status
        training_jobs[job_id] = {
            "status": "initializing",
            "progress": 0,
            "message": "Setting up training job",
            "start_time": pd.Timestamp.now().isoformat(),
            "end_time": None,
            "model_type": config.get("model_type", "multi-disease"),
            "error": None
        }
        logger.info(f"Initialized training job in training_jobs dictionary: {training_jobs[job_id]}")

        logger.info(f"Image directories provided: {image_dirs}")
        logger.info(f"Configuration string provided: {config_str}")

        # Run training directly in the main thread
        train_model_thread(job_id, image_dirs, config)

        return job_id

    except Exception as e:
        logger.exception(f"Error starting training job: {str(e)}")
        raise

def train_model_thread(job_id, image_dirs, config):
    """
    Thread function to execute model training for MRI and CT datasets separately.

    Args:
        job_id (str): Unique identifier for the training job
        image_dirs (list): List of paths to datasets
        config (dict): Configuration parameters
    """
    try:
        logger.info(f"Training thread started for Job ID: {job_id}")

        # Add a log to confirm thread execution
        logger.debug(f"Thread execution confirmed for Job ID: {job_id}")

        logger.info(f"Job ID: {job_id}, Image directories: {image_dirs}, Config: {config}")

        # Iterate over the provided image directories
        for image_dir in image_dirs:
            scan_type = "mri" if "mri" in image_dir.lower() else "ct"

            # Update job status
            update_job_status(job_id, f"loading_data_{scan_type}", 5, f"Loading and preprocessing {scan_type.upper()} data")
            logger.info(f"Updated job status to loading data for {scan_type.upper()} for Job ID: {job_id}")

            # Load and preprocess image data
            train_gen, val_gen = prepare_image_data([image_dir], scan_type)

            # Update job status
            update_job_status(job_id, f"building_model_{scan_type}", 20, f"Building {scan_type.upper()} model architecture")
            logger.info(f"Updated job status to building model for {scan_type.upper()} for Job ID: {job_id}")

            # Build model
            model = build_model(config, (224, 224, 3), 1)

            # Update job status
            update_job_status(job_id, f"training_{scan_type}", 30, f"Training {scan_type.upper()} model")
            logger.info(f"Updated job status to training model for {scan_type.upper()} for Job ID: {job_id}")

            # Train model
            train_model(job_id, model, train_gen, val_gen, config)

            # Update job status
            update_job_status(job_id, f"evaluating_{scan_type}", 90, f"Evaluating {scan_type.upper()} model performance")
            logger.info(f"Updated job status to evaluating model for {scan_type.upper()} for Job ID: {job_id}")

            # Evaluate model
            evaluation = model.evaluate(val_gen)

            # Save model
            models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
            if not os.path.exists(models_dir):
                os.makedirs(models_dir)

            model_path = os.path.join(models_dir, f"{scan_type}_model.h5")
            model.save(model_path)

            # Update job status
            training_jobs[job_id][f"status_{scan_type}"] = "completed"
            training_jobs[job_id][f"progress_{scan_type}"] = 100
            training_jobs[job_id][f"message_{scan_type}"] = f"{scan_type.upper()} model training completed successfully"
            training_jobs[job_id][f"metrics_{scan_type}"] = {
                "val_loss": float(evaluation[0]),
                "val_accuracy": float(evaluation[1])
            }

    except Exception as e:
        logger.exception(f"Error in training job {job_id}: {str(e)}")

        # Update job status with error
        training_jobs[job_id]["status"] = "failed"
        training_jobs[job_id]["message"] = "Model training failed"
        training_jobs[job_id]["end_time"] = pd.Timestamp.now().isoformat()
        training_jobs[job_id]["error"] = str(e)

def update_job_status(job_id, status, progress, message):
    """
    Update the status of a training job.

    Args:
        job_id (str): Job ID
        status (str): Current status
        progress (int): Progress percentage (0-100)
        message (str): Status message
    """
    if job_id in training_jobs:
        training_jobs[job_id]["status"] = status
        training_jobs[job_id]["progress"] = progress
        training_jobs[job_id]["message"] = message

def prepare_image_data(image_dirs, model_type):
    """
    Prepare training and validation DirectoryIterators using ImageDataGenerator.
    """
    # Data augmentation and preprocessing
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2,
        preprocessing_function=preprocess_medical_image
    )
    val_datagen = ImageDataGenerator(
        validation_split=0.2,
        preprocessing_function=preprocess_medical_image
    )
    # Assume only one image_dir per call
    image_dir = image_dirs[0]
    train_gen = train_datagen.flow_from_directory(
        image_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='binary',
        subset='training',
        seed=123
    )
    val_gen = val_datagen.flow_from_directory(
        image_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='binary',
        subset='validation',
        seed=123
    )
    return train_gen, val_gen

def build_model(config, input_shape, num_classes=12):
    """
    Build a CNN model using transfer learning with VGG16 for medical image classification.

    Args:
        config (dict): Configuration parameters
        input_shape (tuple): Shape of input images
        num_classes (int): Number of output classes

    Returns:
        tensorflow.keras.Model: Compiled model
    """
    # Get hyperparameters from config or use defaults
    learning_rate = config.get("learning_rate", 0.001)
    dropout_rate = config.get("dropout_rate", 0.5)

    # Load pre-trained VGG16 model
    base_model = tf.keras.applications.VGG16(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape
    )
    
    # Freeze the base model layers
    base_model.trainable = False
    
    # Create new model with VGG16 base
    model = Sequential([
        # Add preprocessing layer to match VGG16 input requirements
        tf.keras.layers.Lambda(lambda x: tf.keras.applications.vgg16.preprocess_input(x * 255.0)),
        
        # Base model
        base_model,
        
        # Add custom classification layers
        Flatten(),
        Dense(512, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        Dropout(dropout_rate),
        Dense(256, activation='relu'),
        Dropout(dropout_rate),
        Dense(1, activation='sigmoid') if num_classes == 1 else Dense(num_classes, activation='softmax')
    ])

    # Compile model
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    if num_classes == 1:
        # Binary classification
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC()]
        )
    else:
        # Multi-class classification
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
    logger.info(f"Built model with input shape {input_shape}, num_classes {num_classes}")
    # Ensure the model is built before calling summary
    if not model.built:
        model.build((None, *input_shape))
    model.summary(print_fn=logger.info)
    return model

def build_pretrained_model(input_shape=(224, 224, 3), num_classes=1, base_trainable=False):
    """
    Build a VGG16-based pretrained model for transfer learning.

    Args:
        input_shape (tuple): Shape of the input images
        num_classes (int): Number of output classes
        base_trainable (bool): Whether to fine-tune the base model

    Returns:
        tensorflow.keras.Model: Compiled model
    """
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = base_trainable  # Set to True to fine-tune
    model = Sequential()
    model.add(base_model)
    model.add(Flatten())
    model.add(Dense(512, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation='sigmoid'))
    return model

def train_model(job_id, model, train_gen, val_gen, config):
    """
    Train the model with the given data and configuration.

    Args:
        job_id (str): Unique identifier for the training job
        model (tf.keras.Model): Compiled Keras model
        train_gen (DirectoryIterator): Training data generator
        val_gen (DirectoryIterator): Validation data generator
        config (dict): Configuration parameters
    """
    try:
        logger.info(f"Starting training for Job ID: {job_id}")
        # Reset stop_training in case the model was previously stopped
        model.stop_training = False
        # Compute class weights for binary classification
        labels = train_gen.classes if hasattr(train_gen, 'classes') else None
        if labels is not None and len(np.unique(labels)) == 2:
            class_weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
            class_weight_dict = {i: w for i, w in enumerate(class_weights)}
            logger.info(f"Class weights: {class_weight_dict}")
        else:
            class_weight_dict = None

        # Define callbacks
        dual_early_stopping = DualMetricEarlyStopping(
            patience=10,
            min_delta=config.get('min_delta', 0.0),
            restore_best_weights=True,
            verbose=1
        )
        # Save model in expected format: scan_type_disease_binary_model.h5
        scan_type = config.get('scan_type', 'unknown')
        disease = config.get('model_type', 'unknown')
        models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
        if not os.path.exists(models_dir):
            os.makedirs(models_dir)
        model_filename = f"{scan_type}_{disease.replace(' ', '_').lower()}_binary_model.h5"
        model_path = os.path.join(models_dir, model_filename)
        # Use ModelCheckpoint to track both val_loss and val_accuracy for best model
        model_checkpoint = ModelCheckpoint(
            filepath=model_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )

        # Train the model
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=config.get('epochs', 50),
            callbacks=[dual_early_stopping, model_checkpoint],
            verbose=2,
            class_weight=class_weight_dict
        )

        # Log training history
        logger.info(f"Training history for Job ID {job_id}: {history.history}")

    except Exception as e:
        logger.exception(f"Error during training for Job ID {job_id}: {str(e)}")
        update_job_status(job_id, "error", 0, f"Error during training: {str(e)}")
        raise

class CustomProgressCallback(tf.keras.callbacks.Callback):
    """
    Custom callback to update training job status.
    """
    def __init__(self, job_id):
        super().__init__()
        self.job_id = job_id

    def on_epoch_begin(self, epoch, logs=None):
        total_epochs = self.params['epochs']
        progress = 30 + min(60, int(epoch / total_epochs * 60))
        update_job_status(
            self.job_id,
            "training",
            progress,
            f"Training model (epoch {epoch+1}/{total_epochs})"
        )

def get_job_status(job_id):
    """
    Get the status of a specific training job.

    Args:
        job_id (str): Job ID

    Returns:
        dict: Job status details, or None if job not found
    """
    return training_jobs.get(job_id)

def get_all_jobs_status():
    """
    Get status of all training jobs.

    Returns:
        list: List of job status dictionaries
    """
    result = []
    for job_id, status in training_jobs.items():
        result.append({
            "job_id": job_id,
            **status
        })
    return result

class DualMetricEarlyStopping(tf.keras.callbacks.Callback):
    """
    Custom early stopping: stops if neither val_loss decreases nor val_accuracy increases for 'patience' epochs.
    """
    def __init__(self, patience=10, min_delta=0.0, restore_best_weights=True, verbose=1):
        super().__init__()
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.verbose = verbose
        self.wait = 0
        self.best_weights = None
        self.stopped_epoch = 0
        self.best_loss = np.Inf
        self.best_acc = -np.Inf

    def on_train_begin(self, logs=None):
        self.wait = 0
        self.best_loss = np.Inf
        self.best_acc = -np.Inf
        self.best_weights = self.model.get_weights()
        self.stopped_epoch = 0

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current_loss = logs.get('val_loss')
        current_acc = logs.get('val_accuracy')
        improved = False
        msg = f"Epoch {epoch+1}: "
        if current_loss is not None and current_loss < self.best_loss - self.min_delta:
            msg += f"val_loss improved from {self.best_loss:.5f} to {current_loss:.5f}. "
            self.best_loss = current_loss
            improved = True
        if current_acc is not None and current_acc > self.best_acc + self.min_delta:
            msg += f"val_accuracy improved from {self.best_acc:.5f} to {current_acc:.5f}. "
            self.best_acc = current_acc
            improved = True
        if improved:
            self.wait = 0
            self.best_weights = self.model.get_weights()
            print(msg)  # <-- Ensure print statement is always called on improvement
        else:
            self.wait += 1
            print(f"Epoch {epoch+1}: no improvement in val_loss or val_accuracy. Wait {self.wait}/{self.patience}")
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                print(f"\nEpoch {epoch+1}: early stopping (no improvement in val_loss or val_accuracy for {self.patience} epochs)")
                if self.restore_best_weights:
                    self.model.set_weights(self.best_weights)
                self.model.stop_training = True
