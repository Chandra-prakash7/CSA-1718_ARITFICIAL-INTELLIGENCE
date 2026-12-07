import cv2
import numpy as np

# Load pre-trained HOG descriptor with SVM for pedestrian/object detection
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# Create a test image canvas
image = np.zeros((400, 400, 3), dtype=np.uint8)

# Perform object detection
boxes, weights = hog.detectMultiScale(image, winStride=(8, 8))

print("Pre-trained Object Detection Model loaded successfully.")
print(f"Number of objects detected: {len(boxes)}")
