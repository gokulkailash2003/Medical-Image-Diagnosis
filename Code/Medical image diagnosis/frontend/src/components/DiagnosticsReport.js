import React, { useState } from 'react';

const DiagnosticsReport = ({ results }) => {
  const [language, setLanguage] = useState('en');
  if (!results) return null;

  const formatDate = (date) => {
    return new Date(date).toLocaleDateString(language === 'ta' ? 'ta-IN' : 'en-US', {
      year: 'numeric',
      month: 'long',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    });
  };

  // Print handler
  const handlePrint = () => {
    window.print();
  };

  // Use Tamil or English fields based on toggle
  const clinicalFindings = language === 'ta'
    ? (results.clinical_findings_ta || results.clinicalFindings_ta || results.clinicalFindings || results.clinical_findings_en || ('வழங்கப்பட்ட ஸ்கேன் பகுப்பாய்வில் ' + (results.condition_ta || results.condition || '') + ' உள்ளது என்று ' + (results.probability * 100).toFixed(1) + '% நம்பிக்கையுடன் தெரிவிக்கப்படுகிறது.'))
    : (results.clinicalFindings || results.clinical_findings_en || ('Analysis of the provided scan suggests ' + (results.condition || '') + ' with ' + (results.probability * 100).toFixed(1) + '% confidence.'));

  const description = language === 'ta'
    ? (results.description_ta || results.descriptionTa || results.description || results.description_en)
    : (results.description || results.description_en);

  const recommendations = language === 'ta'
    ? (results.recommendations_ta || results.recommendationsTa || results.recommendations || results.recommendations_en || [])
    : (results.recommendations || results.recommendations_en || []);

  const primaryCondition = language === 'ta'
    ? (results.condition_ta || results.condition || '')
    : (results.condition || '');

  const additionalFindings = Array.isArray(results.additional_findings) ? results.additional_findings : [];

  return (
    <div id="print-section" className="bg-white rounded-lg p-6 border border-gray-200">
      <div className="flex justify-between items-center mb-4">
        <h3 className="text-xl font-semibold">{language === 'ta' ? 'மருத்துவ அறிக்கை' : 'Diagnostic Report'}</h3>
        <div className="flex gap-2 items-center">
          <button
            className={`px-2 py-1 rounded text-sm ${language === 'en' ? 'bg-blue-600 text-white' : 'bg-gray-200 text-gray-700'}`}
            onClick={() => setLanguage('en')}
          >
            English
          </button>
          <button
            className={`px-2 py-1 rounded text-sm ${language === 'ta' ? 'bg-blue-600 text-white' : 'bg-gray-200 text-gray-700'}`}
            onClick={() => setLanguage('ta')}
          >
            தமிழ்
          </button>
          <button className="text-blue-600 hover:text-blue-800 text-sm flex items-center ml-2" onClick={handlePrint}>
            <i className="fas fa-print mr-1"></i> {language === 'ta' ? 'அறிக்கையை அச்சிடு' : 'Print Report'}
          </button>
        </div>
      </div>

      <div className="mb-6">
        <p className="text-sm text-gray-500 mb-1">{language === 'ta' ? `அறிக்கை ஐடி: ${results.id || '12345-ABCDE'}` : `Report ID: ${results.id || '12345-ABCDE'}`}</p>
        <p className="text-sm text-gray-500 mb-1">{language === 'ta' ? `உருவாக்கப்பட்டது: ${formatDate(results.timestamp || new Date())}` : `Generated: ${formatDate(results.timestamp || new Date())}`}</p>
      </div>

      <div className="mb-6">
        <h4 className="text-lg font-medium border-b border-gray-200 pb-2 mb-3">{language === 'ta' ? 'மருத்துவ கண்டுபிடிப்புகள்' : 'Clinical Findings'}</h4>
        <p className="mb-4">{clinicalFindings}</p>
        <div className="mb-2">
          <span className="font-semibold">{language === 'ta' ? 'முதன்மை கண்டுபிடிப்பு: ' : 'Primary Prediction: '}</span>
          <span>{primaryCondition}</span>
        </div>
        {additionalFindings.length > 0 && (
          <div className="mb-2">
            <span className="font-semibold">{language === 'ta' ? 'கூடுதல் கண்டுபிடிப்புகள்: ' : 'Additional Findings: ' }</span>
            <ul className="list-disc list-inside ml-5">
              {additionalFindings.map((finding, idx) => (
                <li key={idx}>
                  {(language === 'ta' ? (finding.name_ta || finding.name) : (finding.name || '')) +
                    (finding.probability !== undefined ? (language === 'ta' ? ` (${(finding.probability * 100).toFixed(1)}% நம்பிக்கை)` : ` (${(finding.probability * 100).toFixed(1)}% confidence)`) : '')}
                </li>
              ))}
            </ul>
          </div>
        )}
        {description && (
          <div className="mt-3">
            <h5 className="font-medium text-gray-700 mb-1">{language === 'ta' ? 'நிலை விளக்கம்' : 'Condition Description:'}</h5>
            <p className="text-gray-600 text-sm">{description}</p>
          </div>
        )}
      </div>

      <div className="mb-6">
        <h4 className="text-lg font-medium border-b border-gray-200 pb-2 mb-3">{language === 'ta' ? 'பரிந்துரைகள்' : 'Recommendations'}</h4>
        <ul className="list-disc list-inside space-y-2 text-gray-700">
          {Array.isArray(recommendations) ? recommendations.map((rec, index) => (
            <li key={index}>{rec}</li>
          )) : null}
        </ul>
      </div>

      <div>
        <h4 className="text-lg font-medium border-b border-gray-200 pb-2 mb-3">{language === 'ta' ? 'தொழில்நுட்ப விவரங்கள்' : 'Technical Details'}</h4>
        <div className="grid grid-cols-2 gap-3 text-sm">
          <div>
            <p className="text-gray-600">{language === 'ta' ? 'ஆய்வு முறை' : 'Analysis Method:'}</p>
            <p className="font-medium">Deep Learning CNN</p>
          </div>
          <div>
            <p className="text-gray-600">{language === 'ta' ? 'மாதிரி பதிப்பு' : 'Model Version:'}</p>
            <p className="font-medium">{results.modelVersion || 'v2.3.1'}</p>
          </div>
          <div>
            <p className="text-gray-600">{language === 'ta' ? 'ஸ்கேன் வகை' : 'Scan Type:'}</p>
            <p className="font-medium">{results.scanType || results.scan_type || (language === 'ta' ? 'எம்ஆர்ஐ' : 'MRI')}</p>
          </div>
          <div>
            <p className="text-gray-600">{language === 'ta' ? 'நம்பிக்கை நிலை' : 'Confidence Level:'}</p>
            <p className="font-medium">{(results.probability * 100).toFixed(1)}%</p>
          </div>
        </div>
      </div>

      <div className="mt-6 pt-4 border-t border-gray-200 text-xs text-gray-500">
        <p><strong>{language === 'ta' ? 'குறிப்பு:' : 'Note:'}</strong> {language === 'ta' ? 'இது ஏ.ஐ. உருவாக்கிய அறிக்கை. தகுதியான மருத்துவ நிபுணர் இதை பரிசீலிக்க வேண்டும். இது மருத்துவ ஆலோசனை அல்ல.' : 'This report is generated by an AI system and should be reviewed by a healthcare professional. It does not constitute medical advice or replace proper medical diagnosis.'}</p>
      </div>
    </div>
  );
};

export default DiagnosticsReport;
