import cv2
import numpy as np

# Load pre-trained Haar Cascade model for face detection/recognition
cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(cascade_path)

# Create a sample test image canvas
img = np.zeros((300, 300), dtype=np.uint8)
cv2.circle(img, (150, 150), 50, 255, -1)

# Detect faces using the pre-trained model
faces = face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=2)

print("Pre-trained Face Model Loaded from:", cascade_path.split('\\')[-1])
print(f"Detected Faces Count: {len(faces)}")
