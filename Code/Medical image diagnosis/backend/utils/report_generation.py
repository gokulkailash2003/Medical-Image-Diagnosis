import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# Condition descriptions
CONDITION_DESCRIPTIONS = {
    "Alzheimer's Disease": (
        "Alzheimer's disease is a progressive neurodegenerative disorder characterized by "
        "brain atrophy, particularly in the hippocampus and cerebral cortex. The scan shows "
        "evidence of cerebral atrophy consistent with Alzheimer's disease."
    ),
    "Normal Brain Structure": (
        "The scan shows normal brain morphology with no significant structural abnormalities. "
        "Ventricles, gray/white matter differentiation, and brain parenchyma appear within normal limits."
    ),
    "Brain Tumor": (
        "The scan reveals an abnormal mass consistent with a brain tumor. The lesion demonstrates "
        "characteristics that suggest neoplastic growth, with surrounding edema visible in adjacent tissues."
    ),
    "Parkinson's Disease": (
        "Parkinson's disease is a progressive neurodegenerative disorder that primarily affects movement. "
        "MRI may show subtle changes in the substantia nigra and other brain regions. Clinical correlation is essential."
    ),
    "Lung Cancer": (
        "Lung cancer is a malignant tumor characterized by uncontrolled cell growth in lung tissue. "
        "MRI may show metastatic lesions or secondary effects in the brain. Correlation with chest imaging is recommended."
    ),
    "Normal Lung Structure": (
        "The CT scan shows normal lung morphology with no evidence of masses, nodules, or abnormal signal. "
        "Lung parenchyma and airways appear within normal limits."
    ),
    "Pneumonia": (
        "The CT scan shows areas of consolidation and ground-glass opacities consistent with pneumonia. "
        "There may be associated pleural effusion or air bronchograms. Clinical correlation is recommended."
    ),
    "Stroke": (
        "The scan demonstrates an area of abnormal signal intensity consistent with an ischemic or "
        "hemorrhagic stroke. The affected vascular territory shows changes consistent with infarction."
    ),
    "Brain Hemorrhage": (
        "The scan shows evidence of intracranial hemorrhage. The location and characteristics suggest "
        "either intraparenchymal, subarachnoid, subdural, or epidural hemorrhage."
    ),
    "Skull Fracture": (
        "The scan reveals a discontinuity in the cranial vault consistent with a skull fracture. "
        "Associated soft tissue swelling may be present."
    )
}

# Tamil translations for conditions and common phrases
TAMIL_TRANSLATIONS = {
    "Alzheimer's Disease": "அல்ஸைமர் நோய்",
    "Normal Brain Structure": "சாதாரண மூளை அமைப்பு",
    "Brain Tumor": "மூளை கட்டி",
    "Parkinson's Disease": "பார்கின்சன் நோய்",
    "Lung Cancer": "நுரையீரல் புற்றுநோய்",
    "Normal Lung Structure": "சாதாரண நுரையீரல் அமைப்பு",
    "Pneumonia": "நிமோனியா",
    "Stroke": "பக்கவாதம்",
    "Brain Hemorrhage": "மூளை இரத்தக்கசிவு",
    "Skull Fracture": "தலைமுடி முறிவு",
    "Clinical correlation with patient history and physical examination is advised.": "நோயாளியின் வரலாறு மற்றும் உடல் பரிசோதனையுடன் மருத்துவ ஒப்பீடு பரிந்துரைக்கப்படுகிறது.",
    "Consider follow-up imaging as clinically indicated.": "மருத்துவ ஆலோசனைப்படி தொடர்ந்த படங்களை பரிசீலிக்கவும்.",
    "No specific follow-up imaging is required based on this study alone.": "இந்த ஆய்வின் அடிப்படையில் எந்தவொரு தொடர்ந்த படமும் தேவையில்லை.",
    "Clinical follow-up as needed based on symptoms and clinical concerns.": "அறிகுறிகள் மற்றும் மருத்துவ கவலைகளின் அடிப்படையில் தொடர்ந்த மருத்துவ பராமரிப்பு செய்யவும்.",
    "Note: This is an AI-generated report and should be reviewed by a qualified healthcare professional. It does not constitute medical advice.": "குறிப்பு: இது ஏ.ஐ. உருவாக்கிய அறிக்கை. தகுதியான மருத்துவ நிபுணர் இதை பரிசீலிக்க வேண்டும். இது மருத்துவ ஆலோசனை அல்ல."
}

def translate_to_tamil(text):
    # Translate full sentences/phrases if available, else word-by-word for known conditions/phrases
    if not text:
        return text
    if text in TAMIL_TRANSLATIONS:
        return TAMIL_TRANSLATIONS[text]
    # Try to replace all known English phrases/conditions in the text
    translated = text
    for en, ta in TAMIL_TRANSLATIONS.items():
        translated = translated.replace(en, ta)
    # If nothing was translated, fallback to English
    if translated.strip() == text.strip():
        return text
    return translated

def generate_report(condition, probability, scan_type, additional_findings):
    try:
        timestamp = datetime.now()
        formatted_date = timestamp.strftime("%B %d, %Y")
        description = CONDITION_DESCRIPTIONS.get(condition, 
            "The scan shows findings that require clinical correlation and possibly additional imaging.")
        clinical_findings = generate_clinical_findings(condition, probability, scan_type, additional_findings)
        recommendations = generate_recommendations(condition, probability)

        # Tamil translations (optional, do not affect English fields)
        description_ta = translate_to_tamil(description)
        clinical_findings_ta = translate_to_tamil(clinical_findings)
        recommendations_ta = [translate_to_tamil(r) for r in recommendations]

        report = {
            "timestamp": timestamp.isoformat(),
            "formatted_date": formatted_date,
            "scan_type": scan_type.upper(),
            "condition": condition,
            "probability": probability,
            "description_en": description,
            "clinical_findings_en": clinical_findings,
            "recommendations_en": recommendations,
            "additional_findings": additional_findings
        }
        # Only add Tamil fields if they are different from English
        if description_ta and description_ta != description:
            report["description_ta"] = description_ta
        if clinical_findings_ta and clinical_findings_ta != clinical_findings:
            report["clinical_findings_ta"] = clinical_findings_ta
        if any(t != e for t, e in zip(recommendations_ta, recommendations)):
            report["recommendations_ta"] = recommendations_ta
        return report
    except Exception as e:
        logger.exception(f"Error generating report: {str(e)}")
        return {
            "timestamp": datetime.now().isoformat(),
            "formatted_date": datetime.now().strftime("%B %d, %Y"),
            "scan_type": scan_type.upper(),
            "condition": condition,
            "probability": probability,
            "description_en": "Error generating detailed report.",
            "clinical_findings_en": f"The scan suggests {condition} with {probability:.1%} confidence.",
            "recommendations_en": ["Please consult with a healthcare professional for proper diagnosis."]
        }

def generate_clinical_findings(condition, probability, scan_type, additional_findings):
    """
    Generate the clinical findings text.
    
    Args:
        condition (str): Predicted medical condition
        probability (float): Confidence level for the prediction
        scan_type (str): Type of scan ('mri' or 'ct')
        additional_findings (list): List of additional detected conditions
    
    Returns:
        str: Clinical findings text
    """
    confidence_level = get_confidence_level(probability)
    
    clinical_findings = f"Analysis of the {scan_type.upper()} scan shows {confidence_level} evidence of {condition}. "
    
    # Add scan-specific details
    if scan_type.lower() == 'mri':
        if condition == "Alzheimer's Disease":
            clinical_findings += (
                "The scan shows hippocampal atrophy and enlarged ventricles consistent with neurodegenerative changes. "
                "Cortical thinning is noted in temporal and parietal regions."
            )
        elif condition == "Brain Tumor":
            clinical_findings += (
                "The scan reveals a space-occupying lesion with associated mass effect and surrounding edema. "
                "The lesion demonstrates abnormal signal characteristics with possible contrast enhancement."
            )
        elif condition == "Normal Brain Structure":
            clinical_findings += (
                "Brain parenchyma, ventricles, and extra-axial spaces appear normal. "
                "Gray-white matter differentiation is preserved with no evidence of focal abnormalities."
            )
        elif condition == "Normal Lung Structure":
            clinical_findings += (
                "The MRI scan shows normal lung morphology. "
                "Lung parenchyma and airways appear within normal limits with no evidence of masses or nodules."
            )
    else:  # CT scan
        if condition == "Pneumonia":
            clinical_findings += (
                "The CT scan shows areas of consolidation and ground-glass opacities consistent with pneumonia. "
                "There may be associated pleural effusion or air bronchograms."
            )
        elif condition == "Normal Lung Structure":
            clinical_findings += (
                "The CT scan shows normal lung morphology. "
                "Lung parenchyma and airways appear within normal limits with no evidence of masses or nodules."
            )
        elif condition == "Brain Hemorrhage":
            clinical_findings += (
                "The scan demonstrates a hyperdense region consistent with acute hemorrhage. "
                "The hemorrhage location and characteristics suggest its etiology."
            )
        elif condition == "Normal Structure":
            clinical_findings += (
                "Brain parenchyma demonstrates normal density with no evidence of hemorrhage, mass effect, or infarction. "
                "Ventricles and cisterns are normal in size and configuration."
            )
    
    # Add information about additional findings
    if additional_findings and len(additional_findings) > 0:
        clinical_findings += "\n\nAdditional findings include: "
        for i, finding in enumerate(additional_findings):
            if i > 0:
                clinical_findings += "; "
            clinical_findings += f"{finding['name']} ({finding['probability']:.1%} confidence)"
    
    return clinical_findings

def get_confidence_level(probability):
    """
    Convert numerical probability to descriptive confidence level.
    
    Args:
        probability (float): Confidence level (0-1)
    
    Returns:
        str: Descriptive confidence level
    """
    if probability >= 0.9:
        return "strong"
    elif probability >= 0.7:
        return "substantial"
    elif probability >= 0.5:
        return "moderate"
    else:
        return "limited"

def generate_recommendations(condition, probability):
    """
    Generate recommendations based on condition and confidence.
    
    Args:
        condition (str): Predicted medical condition
        probability (float): Confidence level for the prediction
    
    Returns:
        list: List of recommendation strings
    """
    # Common recommendations for all conditions
    recommendations = [
        "Clinical correlation with patient history and physical examination is advised.",
        "Consider follow-up imaging as clinically indicated."
    ]
    
    # Condition-specific recommendations
    if condition == "Alzheimer's Disease":
        if probability >= 0.7:
            recommendations.extend([
                "Neuropsychological testing is recommended to assess cognitive function.",
                "Consider referral to a neurologist specializing in dementia.",
                "Evaluate for medications that may help manage symptoms."
            ])
        else:
            recommendations.extend([
                "Consider additional imaging modalities like PET scanning.",
                "Monitor for progression of symptoms and changes in cognitive function."
            ])
    
    elif condition == "Brain Tumor":
        if probability >= 0.6:
            recommendations.extend([
                "Urgent neurosurgical consultation is recommended.",
                "Consider contrast-enhanced MRI for further characterization if not already performed.",
                "Tissue diagnosis may be necessary for definitive diagnosis and treatment planning."
            ])
        else:
            recommendations.extend([
                "Short-term follow-up imaging in 1-3 months is advised to assess for changes.",
                "Neurosurgical consultation may be considered based on clinical presentation."
            ])
    
    elif condition == "Pneumonia":
        recommendations.extend([
            "Clinical evaluation for respiratory symptoms and signs.",
            "Consideration of antibiotic therapy based on clinical judgment.",
            "Follow-up imaging to assess resolution or progression of pulmonary findings."
        ])
    
    elif condition == "Stroke":
        recommendations.extend([
            "Urgent neurological consultation.",
            "Vascular imaging to evaluate for stenosis or occlusion.",
            "Consider thrombolysis or thrombectomy if within therapeutic window.",
            "Initiate appropriate secondary prevention strategies."
        ])
    
    elif condition == "Normal Brain Structure" or condition == "Normal Structure":
        if probability >= 0.8:
            recommendations = [
                "No specific follow-up imaging is required based on this study alone.",
                "Clinical follow-up as needed based on symptoms and clinical concerns."
            ]
        else:
            recommendations.extend([
                "Consider clinical follow-up and additional imaging if symptoms persist or worsen.",
            ])
    
    # Add disclaimer
    recommendations.append(
        "Note: This is an AI-generated report and should be reviewed by a qualified healthcare professional. "
        "It does not constitute medical advice."
    )
    
    return recommendations
