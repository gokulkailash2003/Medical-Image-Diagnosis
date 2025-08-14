import json
import os
from utils.model_training import start_training_job

# Define sample image directories and configuration
image_dirs = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sample_data', 'mri_dataset'),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sample_data', 'ct_dataset')
]

config = {
    "model_type": "multi-disease",
    "learning_rate": 0.001,
    "dropout_rate": 0.5,
    "batch_size": 32,
    "epochs": 10,
    "early_stopping_patience": 3
}

# Convert config to JSON string
config_str = json.dumps(config)

# Start the training job
job_id = start_training_job(image_dirs, config_str)
print(f"Training job started with Job ID: {job_id}")
