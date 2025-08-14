import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress most TensorFlow warnings
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
import tensorflow as tf
tf.get_logger().setLevel('ERROR')  # Suppress TensorFlow INFO and WARNING logs

# Enable GPU memory growth for TensorFlow (if GPU is available)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[INFO] {len(gpus)} GPU(s) detected. Memory growth enabled.")
    except Exception as e:
        print(f"[WARNING] Could not set GPU memory growth: {e}")

import json
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from utils.model_training import build_model, build_pretrained_model
from utils.common_preprocessing import preprocess_medical_image
from tqdm import tqdm
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

# TQDM progress bar for training
class TQDMProgressBar(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.epochs = self.params['epochs']
        self.steps = self.params['steps']
        self.current_step = 0
        self.epoch_start_time = None
        self.bar_length = 30  # Length of the progress bar

    def on_epoch_begin(self, epoch, logs=None):
        self.current_step = 0
        self.epoch_start_time = time.time()

    def on_train_batch_end(self, batch, logs=None):
        self.current_step += 1
        logs = logs or {}
        elapsed_time = time.time() - self.epoch_start_time
        steps_per_sec = self.current_step / elapsed_time if elapsed_time > 0 else 0
        minutes = int(elapsed_time // 60)
        seconds = int(elapsed_time % 60)
        
        # Calculate progress bar
        progress = self.current_step / self.steps
        block = int(round(self.bar_length * progress))
        progress_bar = "=" * (block-1) + ">" + " " * (self.bar_length - block)
        
        print(f"\r{self.current_step}/{self.steps} [{progress_bar}] - {minutes}:{seconds:02d} {steps_per_sec:.1f}s/step - accuracy: {logs.get('accuracy', 0):.4f} - loss: {logs.get('loss', 0):.4f}", end='', flush=True)

    def on_epoch_end(self, epoch, logs=None):
        print()  # New line after each epoch

def split_dataset(dataset, val_split=0.2, shuffle=True, seed=42):
    ds = list(dataset)
    n = len(ds)
    idxs = np.arange(n)
    if shuffle:
        np.random.seed(seed)
        np.random.shuffle(idxs)
    val_size = int(n * val_split)
    val_idxs = idxs[:val_size]
    train_idxs = idxs[val_size:]
    train_ds = [ds[i] for i in train_idxs]
    val_ds = [ds[i] for i in val_idxs]
    return tf.data.Dataset.from_tensor_slices(train_ds), tf.data.Dataset.from_tensor_slices(val_ds)

def train_binary_classifier(disease_dir, disease_name, scan_type):
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    model_filename = f"{scan_type}_{disease_name.replace(' ', '_').lower()}_binary_model.h5"
    model_path = os.path.join(models_dir, model_filename)
    # Skip training if model already exists
    if os.path.exists(model_path):
        print(f"[SKIP] Model already exists for {scan_type.upper()} - {disease_name}: {model_path}. Skipping training.")
        return
    print(f"\n===== Starting Binary Training for {scan_type.upper()} - {disease_name} =====")
    config = {
        "model_type": disease_name,
        "learning_rate": 0.001,
        "dropout_rate": 0.5,
        "batch_size": 32,
        "epochs": 50,  # Increased epochs to give more room for convergence
        "early_stopping_patience": 7,  # Increased patience
        "min_delta": 0.001  # Minimum change to qualify as an improvement
    }
    # Data Augmentation for training set with custom preprocessing
    from utils.common_preprocessing import preprocess_medical_image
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
    ds_train = train_datagen.flow_from_directory(
        disease_dir,
        target_size=(224, 224),
        batch_size=config["batch_size"],
        class_mode='binary',
        subset='training',
        seed=42
    )
    ds_val = val_datagen.flow_from_directory(
        disease_dir,
        target_size=(224, 224),
        batch_size=config["batch_size"],
        class_mode='binary',
        subset='validation',
        seed=42
    )
    # Compute class weights for binary classification
    labels = ds_train.classes
    # Automatically compute balanced class weights for each disease
    class_weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
    class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
    print(f"Class weights (BALANCED): {class_weight_dict}")
    # Print class names and image counts for debugging
    print(f"Class names: {ds_train.class_indices}")
    # Model: Use VGG16 pretrained model
    input_shape = (224, 224, 3)
    model = build_pretrained_model(input_shape, num_classes=1, base_trainable=False)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config["learning_rate"]),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    # Add preprocessing to match backend    from utils.common_preprocessing import preprocess_medical_image

    def preprocess_for_training(image, label):
        image = preprocess_medical_image(image)
        return image, label

    # Remove .map and .prefetch calls, as DirectoryIterator does not support them
    # ds_train = ds_train.map(preprocess_for_training, num_parallel_calls=tf.data.AUTOTUNE)
    # ds_val = ds_val.map(preprocess_for_training, num_parallel_calls=tf.data.AUTOTUNE)
    # ds_train = ds_train.prefetch(tf.data.AUTOTUNE)
    # ds_val = ds_val.prefetch(tf.data.AUTOTUNE)    # Save the trained model
    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    # Use the same unique filename for checkpoint and final model
    model_filename = f"{scan_type}_{disease_name.replace(' ', '_').lower()}_binary_model.h5"
    model_path = os.path.join(models_dir, model_filename)
    # Update ModelCheckpoint to use unique filename
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=model_path,
        monitor='val_loss',
        save_best_only=True,
        mode='min',
        verbose=1
    )
    
    tqdm_callback = TQDMProgressBar()
    # Fit model with only checkpoint and TQDM progress bar (no early stopping)
    history = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=config["epochs"],
        callbacks=[checkpoint, tqdm_callback],
        verbose=0,  # Suppress default TensorFlow output
        class_weight=class_weight_dict
    )
    # Fine-tune last convolutional block of VGG16
    print("\n[INFO] Unfreezing last convolutional block of VGG16 for fine-tuning...")
    base_model = None
    # Find the VGG16 base model by class name or layer name
    for layer in model.layers:
        # VGG16 base is a Model, not the VGG16 function/class
        if hasattr(layer, 'name') and 'vgg16' in layer.name.lower():
            base_model = layer
            break
        # For some cases, the VGG16 base may be wrapped in a Lambda or other layer
        if hasattr(layer, 'layers'):
            for sublayer in layer.layers:
                if hasattr(sublayer, 'name') and 'vgg16' in sublayer.name.lower():
                    base_model = sublayer
                    break
    if base_model is None:
        raise ValueError("VGG16 base model not found in model.layers")
    # Freeze all layers first
    for layer in base_model.layers:
        layer.trainable = False
    # Unfreeze last convolutional block (last 4 Conv2D layers)
    conv_count = 0
    for layer in reversed(base_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            layer.trainable = True
            conv_count += 1
            if conv_count >= 4:
                break
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config["learning_rate"] * 0.1),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    # Remove early stopping from callbacks for both training and fine-tuning
    callbacks = [checkpoint, tqdm_callback]
    history_finetune = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=10,  # Fewer epochs for fine-tuning
        callbacks=callbacks,
        verbose=0,
        class_weight=class_weight_dict
    )
    # Save training history to file for debugging
    history_dict = history.history.copy()
    history_dict_finetune = history_finetune.history.copy()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'training_logs')
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    out_path = os.path.join(out_dir, f"{scan_type}_{disease_name.replace(' ', '_').lower()}_history.json")
    with open(out_path, 'w') as f:
        json.dump({
            'initial_training': history_dict,
            'finetune': history_dict_finetune
        }, f, indent=2)
    print(f"[INFO] Training history saved to {out_path}")
    # Print training summary
    print("\nTraining Summary:")
    print(f"Best validation loss: {min(history.history['val_loss']):.4f}")
    print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")
    print(f"Training stopped at epoch {len(history.history['loss'])} out of {config['epochs']}")
    # Custom threshold for prediction
    def evaluate_model_on_validation(model, ds_val, class_names, threshold=0.05):
        y_true = []
        y_pred = []
        for i in range(len(ds_val)):
            images, labels = ds_val[i]
            preds = model.predict(images)
            preds = (preds.flatten() >= threshold).astype(int)
            labels_np = labels if isinstance(labels, np.ndarray) else labels.numpy()
            y_true.extend(labels_np.flatten().astype(int).tolist())
            y_pred.extend(preds.tolist())
        cm = confusion_matrix(y_true, y_pred)
        print(f"Confusion Matrix (threshold={threshold}):\n", cm)
        print("Classification Report:\n", classification_report(y_true, y_pred, target_names=class_names))
        plt.figure(figsize=(6,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix')
        plt.show()
    # Evaluate on validation set and print confusion matrix
    class_names = ["Negative", "Positive"]
    evaluate_model_on_validation(model, ds_val, class_names, threshold=0.05)
    print(f"===== Binary Training Complete for {scan_type.upper()} - {disease_name} =====\n")

def evaluate_model_on_validation(model, ds_val, class_names):
    y_true = []
    y_pred = []
    for i in range(len(ds_val)):
        images, labels = ds_val[i]
        preds = model.predict(images)
        preds = (preds.flatten() >= 0.5).astype(int)
        labels_np = labels if isinstance(labels, np.ndarray) else labels.numpy()
        y_true.extend(labels_np.flatten().astype(int).tolist())
        y_pred.extend(preds.tolist())
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:\n", cm)
    print("Classification Report:\n", classification_report(y_true, y_pred, target_names=class_names))
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

if __name__ == "__main__":
    # Get absolute path to the backend directory
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    mri_base = os.path.join(backend_dir, "sample_data", "mri_dataset")
    for disease in os.listdir(mri_base):
        disease_path = os.path.join(mri_base, disease)
        if os.path.isdir(disease_path):
            subfolders = [f.name for f in os.scandir(disease_path) if f.is_dir()]
            if len(subfolders) == 2:
                # Always retrain for evaluation
                train_binary_classifier(disease_path, disease, 'mri')
    # CT
    ct_base = os.path.join(backend_dir, "sample_data", "ct_dataset")
    for disease in os.listdir(ct_base):
        disease_path = os.path.join(ct_base, disease)
        if os.path.isdir(disease_path):
            subfolders = [f.name for f in os.scandir(disease_path) if f.is_dir()]
            if len(subfolders) == 2:
                # Always retrain for evaluation
                train_binary_classifier(disease_path, disease, 'ct')
