import React, { useState, useRef } from 'react';
import { uploadImage } from '../utils/api';
import brainIcon from '../assets/brain_icon.svg';
import ctIcon from '../assets/ct_icon.svg';

// Disease options for each scan type (excluding normal structures)
const DISEASE_OPTIONS = {
  mri: [
    { label: "Alzheimer's Disease", value: "Alzheimer's Disease" },
    { label: "Brain Tumor", value: "Brain Tumor" },
    { label: "Parkinson's Disease", value: "Parkinson's Disease" },
    { label: "Lung Cancer", value: "Lung Cancer" }
  ],
  ct: [
    { label: "Pneumonia", value: "Pneumonia" },
    { label: "Stroke", value: "Stroke" },
    { label: "Brain Hemorrhage", value: "Brain Hemorrhage" },
    { label: "Skull Fracture", value: "Skull Fracture" }
  ]
};

const UploadForm = ({ 
  setUploadedImage, 
  setIsLoading, 
  setError, 
  scanType, 
  setScanType,
  setAnalysisResults 
}) => {
  const [isDragging, setIsDragging] = useState(false);
  const [selectedDisease, setSelectedDisease] = useState(DISEASE_OPTIONS[scanType][0].value);
  const fileInputRef = useRef(null);

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelection(e.dataTransfer.files[0]);
    }
  };

  const handleFileInputChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFileSelection(e.target.files[0]);
    }
  };

  const handleButtonClick = () => {
    fileInputRef.current.click();
  };

  const validateImageFile = (file) => {
    // Check file type
    const validTypes = ['image/jpeg', 'image/png', 'image/dicom', 'application/dicom'];
    if (!validTypes.includes(file.type) && !file.name.endsWith('.dcm')) {
      setError('Invalid file type. Please upload a JPEG, PNG, or DICOM image.');
      return false;
    }
    
    // Check file size (max 10MB)
    if (file.size > 10 * 1024 * 1024) {
      setError('File too large. Maximum size is 10MB.');
      return false;
    }
    
    return true;
  };

  const handleFileSelection = async (file) => {
    if (!validateImageFile(file)) {
      return;
    }
    setUploadedImage(file);
    setError(null);
    setIsLoading(true);
    try {
      // Send file, scanType, and disease
      const response = await uploadImage(file, scanType, selectedDisease);
      setAnalysisResults(response);
    } catch (error) {
      console.error('Error uploading image:', error);
      setError(error.message || 'Error processing image. Please try again.');
    } finally {
      setIsLoading(false);
    }
  };

  // Update disease when scanType changes
  React.useEffect(() => {
    setSelectedDisease(DISEASE_OPTIONS[scanType][0].value);
  }, [scanType]);

  return (
    <div className="max-w-2xl mx-auto">
      <div className="mb-6">
        <div className="flex justify-center space-x-4">
          <button
            type="button"
            className={`flex flex-col items-center p-4 rounded-lg border-2 transition-colors ${
              scanType === 'mri' 
                ? 'border-blue-500 bg-blue-50 text-blue-700' 
                : 'border-gray-200 hover:border-blue-300 text-gray-700'
            }`}
            onClick={() => { setScanType('mri'); }}
          >
            <img src={brainIcon} alt="MRI" className="w-12 h-12 mb-2" />
            <span className="font-medium">MRI Scan</span>
          </button>
          <button
            type="button"
            className={`flex flex-col items-center p-4 rounded-lg border-2 transition-colors ${
              scanType === 'ct' 
                ? 'border-blue-500 bg-blue-50 text-blue-700' 
                : 'border-gray-200 hover:border-blue-300 text-gray-700'
            }`}
            onClick={() => { setScanType('ct'); }}
          >
            <img src={ctIcon} alt="CT" className="w-12 h-12 mb-2" />
            <span className="font-medium">CT Scan</span>
          </button>
        </div>
      </div>
      <div className="mb-6">
        <label htmlFor="disease-select" className="block mb-2 font-medium text-gray-700">Select Disease</label>
        <select
          id="disease-select"
          className="w-full p-2 border border-gray-300 rounded"
          value={selectedDisease}
          onChange={e => setSelectedDisease(e.target.value)}
        >
          {DISEASE_OPTIONS[scanType].map(opt => (
            <option key={opt.value} value={opt.value}>{opt.label}</option>
          ))}
        </select>
      </div>
      <div 
        className={`border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-colors ${
          isDragging ? 'border-blue-500 bg-blue-50' : 'border-gray-300 hover:border-blue-400'
        }`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={handleButtonClick}
      >
        <input
          type="file"
          ref={fileInputRef}
          className="hidden"
          accept=".jpg,.jpeg,.png,.dcm"
          onChange={handleFileInputChange}
        />
        <i className="fas fa-cloud-upload-alt text-4xl text-blue-500 mb-3"></i>
        <h3 className="text-lg font-medium text-gray-700 mb-2">
          {scanType === 'mri' ? 'Upload MRI Scan' : 'Upload CT Scan'}
        </h3>
        <p className="text-gray-500 mb-4">
          Drag and drop your {scanType.toUpperCase()} image here or click to browse
        </p>
        <p className="text-xs text-gray-400">
          Supported formats: JPEG, PNG, DICOM (max. 10MB)
        </p>
      </div>
    </div>
  );
};

export default UploadForm;
