# Medical Diagnosis AI using Deep Learning

## Project Overview

This project is an AI-powered medical diagnosis system for detecting pneumonia from chest X-ray images using Deep Learning and ResNet50.

The system can:
- Detect pneumonia from chest X-rays
- Predict disease using a trained CNN model
- Upload images through a Flask web app
- Generate Grad-CAM heatmaps for explainable AI visualization

---

## Technologies Used

- Python
- TensorFlow / Keras
- ResNet50
- Flask
- OpenCV
- NumPy

---

## Features

- Chest X-ray classification
- Pneumonia detection
- Transfer learning using ResNet50
- Web application using Flask
- Explainable AI using Grad-CAM
- Heatmap visualization

---

## Project Structure

Medical-Diagnosis-AI/

├── app.py

├── train.py

├── predict.py

├── gradcam.py

├── sample.jpg

├── gradcam_output.jpg

├── dataset/

├── models/

│ └── xray_model.h5

├── templates/

│ └── index.html

├── static/

└── README.md

---

## Dataset

Dataset used:
Chest X-ray Pneumonia Dataset from Kaggle.

---

## How to Run

### Install Dependencies

pip install tensorflow flask opencv-python numpy

---

### Train Model

python train.py

---

### Run Prediction

python predict.py

---

### Run Web App

python app.py

---

### Generate Grad-CAM

python gradcam.py

---

## Output

- Pneumonia prediction
- Flask web interface
- Heatmap visualization

---
## Output
The model predicts pneumonia from chest X-ray images successfully.

---

## 📸 Project Screenshots

### 🏠 Home Page
![Home](screenshots/home.png)

### 🔍 Prediction Output - Normal
![Normal](screenshots/prediction_normal.png)

### 🔍 Prediction Output - Pneumonia
![Pneumonia](screenshots/prediction_pneumonia.png)

### 🌡 GradCAM Visualization
![GradCAM](screenshots/gradcam.png)

---

## Conclusion
This project demonstrates the use of deep learning in medical image diagnosis.

## Future Improvements

- MRI tumor detection
- Multi-disease classification
- Cloud deployment using AWS
- Real-time hospital integration
- Advanced explainable AI

---

## Author

Priya C