import requests
from PIL import Image
import io

img = Image.new("RGB", (100, 100), color="black")
img_bytes = io.BytesIO()
img.save(img_bytes, format="JPEG")
img_bytes.seek(0)

url = "http://localhost:8000/api/v1/upload-case"
files = {"xray_image": ("sample_xray.jpg", img_bytes, "image/jpeg")}
data = {"clinical_notes": "Patient Rahul Sharma (Phone: 9876543210) visited with chest pain."}

response = requests.post(url, files=files, data=data)
print("Status Code:", response.status_code)
print("Server Output:\n", response.json())
