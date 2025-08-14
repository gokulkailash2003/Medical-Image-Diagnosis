# Medical Image Diagnostics Application

A web application for medical image diagnostics using deep learning. This application allows users to upload medical scans (MRI and CT) and provides AI-powered analysis to identify various diseases and conditions.

## Features

- User-friendly interface for uploading medical images
- Support for MRI and CT scan analysis
- Deep learning-based disease identification
- Detailed diagnostic reports
- Model training capabilities using CSV data

## Tech Stack

### Frontend
- React 
- Tailwind CSS
- Chart.js for visualizations
- Axios for API requests

### Backend
- Python Flask
- TensorFlow/Keras for deep learning models
- OpenCV for image processing
- Pandas for data handling

## Getting Started

### Prerequisites
- Node.js and npm for frontend
- Python 3.7+ for backend
- Recommended: Visual Studio Code

### Setup and Installation

#### Frontend Setup
1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Start the development server:
   ```bash
   npm start
   ```
   The frontend will be available at http://localhost:5000

#### Backend Setup
1. Navigate to the backend directory:
   ```bash
   cd backend
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install flask flask-cors tensorflow numpy opencv-python pillow pydicom pandas scikit-learn
   