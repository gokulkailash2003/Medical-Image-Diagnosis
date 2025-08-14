import requests

# Updated to handle file paths with spaces
def test_disease(disease, scan_type, file_path):
    url = "http://127.0.0.1:8000/api/analyze"
    with open(file_path, "rb") as image_file:
        files = {"image": image_file}
        data = {"scan_type": scan_type, "disease": disease}

        response = requests.post(url, files=files, data=data)
        print(f"Testing {disease} ({scan_type})")
        print("Status Code:", response.status_code)
        print("Response:", response.json())

# Corrected file paths for all diseases
diseases_to_test = [
    ("Lung Cancer Disease", "mri", "backend/uploads/Lung_Cancer_Disease_Lung_Cancer_Disease_Lung_Cancer_Disease_Lung_MRI_1.png"),
    ("Normal Brain Structure Condition", "mri", "backend/uploads/IM-0005-0001.jpeg"),
    ("Normal Lung Structure Condition", "mri", "backend/uploads/LUNG_MRI_NC_12.jpg"),
    ("Brain Hemorrhage Disease", "ct", "backend/uploads/non-accidental-injury-skull-fracture-subarachnoid-haemorrhage-and-subdural-haematoma_1_0_1866.png"),
    ("Pneumonia Disease", "ct", "backend/uploads/890_11_0_1845.png"),
    ("Skull Fracture Disease", "ct", "backend/uploads/890_21_0_6758.png"),
    ("Stroke Disease", "ct", "backend/uploads/220_0_3377.png")
]

for disease, scan_type, file_path in diseases_to_test:
    test_disease(disease, scan_type, file_path)
