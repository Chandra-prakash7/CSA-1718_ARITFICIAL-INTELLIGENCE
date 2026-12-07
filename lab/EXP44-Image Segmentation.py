import cv2
import numpy as np

# Create a sample synthetic grayscale image with foreground object
image = np.zeros((100, 100), dtype=np.uint8)
image[30:70, 30:70] = 180  # Foreground square

# Apply Otsu's thresholding for image segmentation
threshold_val, segmented = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

print("Original Image Shape:", image.shape)
print("Optimal Segmentation Threshold:", threshold_val)
print("Segmented Background Pixels:", np.sum(segmented == 0))
print("Segmented Foreground Pixels:", np.sum(segmented == 255))
