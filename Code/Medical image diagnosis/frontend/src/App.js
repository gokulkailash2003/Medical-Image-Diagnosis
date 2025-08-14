import React, { useState } from 'react';
import Header from './components/Header';
import Footer from './components/Footer';
import UploadForm from './components/UploadForm';
import ResultsDisplay from './components/ResultsDisplay';
import DiagnosticsReport from './components/DiagnosticsReport';
import LoadingSpinner from './components/LoadingSpinner';

function App() {
  const [uploadedImage, setUploadedImage] = useState(null);
  const [analysisResults, setAnalysisResults] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [scanType, setScanType] = useState('mri'); // 'mri' or 'ct'

  const handleReset = () => {
    setUploadedImage(null);
    setAnalysisResults(null);
    setError(null);
  };

  return (
    <div className="flex flex-col min-h-screen">
      <Header />
      
      <main className="flex-grow container mx-auto px-4 py-8">
        <div className="max-w-6xl mx-auto">
          {isLoading && <LoadingSpinner />}
          
          {error && (
            <div className="bg-red-100 border-l-4 border-red-500 text-red-700 p-4 mb-6" role="alert">
              <p className="font-bold">Error</p>
              <p>{error}</p>
              <button 
                onClick={handleReset}
                className="mt-2 bg-red-500 hover:bg-red-600 text-white px-4 py-2 rounded"
              >
                Try Again
              </button>
            </div>
          )}

          {!uploadedImage && !analysisResults && !isLoading && (
            <div className="text-center mb-8">
              <h2 className="text-3xl font-bold text-gray-800 mb-4">Medical Image Diagnostics</h2>
              <p className="text-lg text-gray-600 mb-8">
                Upload MRI or CT scans for AI-powered analysis and diagnostics.
              </p>
              
              <UploadForm 
                setUploadedImage={setUploadedImage} 
                setIsLoading={setIsLoading} 
                setError={setError}
                scanType={scanType}
                setScanType={setScanType}
                setAnalysisResults={setAnalysisResults}
              />
            </div>
          )}

          {uploadedImage && !analysisResults && !isLoading && (
            <div className="text-center">
              <h3 className="text-xl font-semibold mb-4">Preview of Uploaded Image</h3>
              <div className="flex justify-center mb-4">
                <img 
                  src={URL.createObjectURL(uploadedImage)} 
                  alt="Uploaded scan" 
                  className="max-w-full h-auto max-h-96 border border-gray-300 rounded shadow-sm"
                />
              </div>
              <button 
                onClick={handleReset}
                className="bg-gray-500 hover:bg-gray-600 text-white px-4 py-2 rounded mr-2"
              >
                Cancel
              </button>
            </div>
          )}

          {analysisResults && !isLoading && (
            <div className="bg-white p-6 rounded-lg shadow-md">
              <div className="flex justify-between items-center mb-6">
                <h3 className="text-2xl font-bold text-gray-800">Analysis Results</h3>
                <button 
                  onClick={handleReset}
                  className="bg-blue-500 hover:bg-blue-600 text-white px-4 py-2 rounded"
                >
                  New Analysis
                </button>
              </div>
              
              <div className="grid md:grid-cols-2 gap-6">
                <ResultsDisplay 
                  results={analysisResults} 
                  uploadedImage={uploadedImage} 
                  scanType={scanType}
                />
                <DiagnosticsReport results={analysisResults} />
              </div>
            </div>
          )}
        </div>
      </main>
      
      <Footer />
    </div>
  );
}

export default App;
