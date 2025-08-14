import axios from 'axios';

// Base URL for our backend API
const API_BASE_URL = 'http://localhost:8000/api';

// Create axios instance
const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

/**
 * Upload medical scan image to the backend for analysis
 * @param {File} file - The image file to upload
 * @param {string} scanType - The type of scan ('mri' or 'ct')
 * @param {string} disease - The disease to predict
 * @returns {Promise} - Promise with the analysis results
 */
export const uploadImage = async (file, scanType, disease) => {
  try {
    const formData = new FormData();
    formData.append('image', file);
    formData.append('scan_type', scanType);
    formData.append('disease', disease);

    const response = await axios.post(`${API_BASE_URL}/analyze`, formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });

    return response.data;
  } catch (error) {
    console.error('Error uploading image:', error);
    
    if (error.response) {
      // Server responded with an error
      throw new Error(error.response.data.message || 'Error processing the image');
    } else if (error.request) {
      // Request made but no response
      throw new Error('Unable to connect to the server. Please check your internet connection.');
    } else {
      // Error setting up the request
      throw new Error('Error uploading image. Please try again.');
    }
  }
};

/**
 * Fetch model training status
 * @returns {Promise} - Promise with the training status
 */
export const getTrainingStatus = async () => {
  try {
    const response = await api.get('/training/status');
    return response.data;
  } catch (error) {
    console.error('Error fetching training status:', error);
    throw error;
  }
};

/**
 * Train model with CSV data
 * @param {File} csvFile - CSV file containing training data
 * @param {Object} trainingConfig - Configuration for model training
 * @returns {Promise} - Promise with the training job details
 */
export const trainModelWithCSV = async (csvFile, trainingConfig) => {
  try {
    const formData = new FormData();
    formData.append('csv_file', csvFile);
    formData.append('config', JSON.stringify(trainingConfig));

    const response = await axios.post(`${API_BASE_URL}/training/start`, formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });

    return response.data;
  } catch (error) {
    console.error('Error starting model training:', error);
    throw error;
  }
};

export default api;
