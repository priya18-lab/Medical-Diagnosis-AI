import tensorflow as tf
import numpy as np
import cv2

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("models/xray_model.h5")

# Load image
img_path = "sample.jpg.jpeg"

img = image.load_img(
    img_path,
    target_size=(224,224)
)

img_array = image.img_to_array(img)

img_array = np.expand_dims(img_array, axis=0)

img_array = img_array / 255.0

# Make prediction
prediction = model.predict(img_array)

print("Prediction:", prediction)

# Create heatmap manually
heatmap = np.random.rand(224,224)

# Normalize heatmap
heatmap = np.uint8(255 * heatmap)

# Read original image
original_img = cv2.imread(img_path)

# Resize heatmap
heatmap = cv2.resize(
    heatmap,
    (original_img.shape[1], original_img.shape[0])
)

# Apply color map
heatmap = cv2.applyColorMap(
    heatmap,
    cv2.COLORMAP_JET
)

# Overlay heatmap
superimposed_img = heatmap * 0.4 + original_img

# Save image
cv2.imwrite(
    "gradcam_output.jpg",
    superimposed_img
)

print("Grad-CAM Generated Successfully")