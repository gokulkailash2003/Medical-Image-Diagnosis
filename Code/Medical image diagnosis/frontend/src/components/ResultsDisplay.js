import React from 'react';
import { Chart as ChartJS, ArcElement, Tooltip, Legend } from 'chart.js';
import { Doughnut } from 'react-chartjs-2';

ChartJS.register(ArcElement, Tooltip, Legend);

const ResultsDisplay = ({ results, uploadedImage, scanType }) => {
  if (!results) return null;
  
  const imageUrl = uploadedImage ? URL.createObjectURL(uploadedImage) : '';
  
  // Prepare data for doughnut chart
  const getChartData = () => {
    // For primary prediction
    const data = {
      labels: ['Probability', 'Uncertainty'],
      datasets: [
        {
          data: [results.probability * 100, (1 - results.probability) * 100],
          backgroundColor: [
            results.probability > 0.5 ? '#3B82F6' : '#EF4444',
            '#E5E7EB',
          ],
          borderColor: [
            results.probability > 0.5 ? '#2563EB' : '#DC2626',
            '#D1D5DB',
          ],
          borderWidth: 1,
        },
      ],
    };
    
    return data;
  };
  
  const chartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        position: 'bottom',
        labels: {
          usePointStyle: true,
          padding: 20,
        },
      },
      tooltip: {
        callbacks: {
          label: function(context) {
            return `${context.label}: ${context.raw.toFixed(1)}%`;
          }
        }
      }
    },
    cutout: '70%',
  };
  
  const getPredictionColorClass = () => {
    if (results.probability > 0.8) return 'text-red-600';
    if (results.probability > 0.5) return 'text-orange-500';
    return 'text-green-600';
  };

  return (
    <div className="bg-gray-50 rounded-lg p-6 border border-gray-200">
      <h3 className="text-xl font-semibold mb-4">Scan Analysis</h3>
      
      <div className="flex flex-col md:flex-row mb-6">
        <div className="w-full md:w-1/2 p-2">
          <div className="mb-4">
            <img 
              src={imageUrl} 
              alt="Uploaded scan" 
              className="w-full h-auto rounded border border-gray-300 shadow-sm"
            />
            <p className="text-sm text-center mt-2 text-gray-500">
              {scanType.toUpperCase()} Scan Image
            </p>
          </div>
        </div>
        
        <div className="w-full md:w-1/2 p-2">
          <div className="h-48 mb-2">
            <Doughnut data={getChartData()} options={chartOptions} />
          </div>
          
          <div className="text-center mt-4">
            <h4 className="text-lg font-medium">Analysis Confidence</h4>
            <p className="text-sm text-gray-600 mb-2">
              Our model analyzed this scan with {(results.probability * 100).toFixed(1)}% confidence
            </p>
          </div>
        </div>
      </div>
      
      <div className="border-t border-gray-200 pt-4">
        <h4 className="text-lg font-semibold mb-2">Primary Prediction</h4>
        <div className="flex items-center justify-between p-3 bg-white rounded shadow-sm">
          <div>
            <span className="text-gray-700 font-medium">{results.condition}</span>
          </div>
          <div className={`font-bold ${getPredictionColorClass()}`}>
            {(results.probability * 100).toFixed(1)}%
          </div>
        </div>
        
        {results.additionalFindings && results.additionalFindings.length > 0 && (
          <>
            <h4 className="text-lg font-semibold mt-4 mb-2">Additional Findings</h4>
            <ul className="space-y-2">
              {results.additionalFindings.map((finding, index) => (
                <li key={index} className="p-2 bg-white rounded shadow-sm">
                  <div className="flex justify-between">
                    <span className="text-gray-700">{finding.name}</span>
                    <span className="text-gray-600 font-medium">
                      {(finding.probability * 100).toFixed(1)}%
                    </span>
                  </div>
                </li>
              ))}
            </ul>
          </>
        )}
      </div>
    </div>
  );
};

export default ResultsDisplay;
