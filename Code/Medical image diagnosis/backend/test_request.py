import requests

url = "http://127.0.0.1:8000/api/analyze"
files = {"image": open("c:\\Users\\user\\OneDrive\\Desktop\\Final Year Project\\Code\\Medical image diagnosis\\backend\\uploads\\Alzheimers_1.jpg", "rb")}
data = {"scan_type": "mri", "disease": "Alzheimers"}

response = requests.post(url, files=files, data=data)
print(response.json())
