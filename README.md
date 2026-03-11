# Brain Tumor Detection using CNN

This project implements a Convolutional Neural Network (CNN) to detect the presence of brain tumors from MRI images. The model processes MRI scans through a preprocessing pipeline and classifies them into two categories: **tumor** and **non-tumor**.

## Project Overview

Brain tumors are among the most critical neurological conditions, and early detection can significantly improve treatment outcomes. This project explores the use of deep learning techniques to automatically analyze MRI images and assist in tumor detection.

The system includes image preprocessing, model training, and performance evaluation using common machine learning metrics.

## Image Preprocessing

MRI images often contain background structures and noise that may affect model performance. Therefore, a preprocessing pipeline is applied before training the neural network. The preprocessing stage includes:

- Converting images to grayscale format
- Applying Gaussian blur to reduce noise
- Thresholding and morphological operations to isolate the brain region
- Contour detection to locate the main brain area
- Cropping and resizing the image
- Normalizing pixel values before feeding them into the neural network

These steps help the model focus on relevant brain features.

## CNN Model

The classification model is implemented using **TensorFlow/Keras** and follows a convolutional neural network architecture. The network contains convolution layers for feature extraction, pooling layers for dimensionality reduction, and fully connected layers for classification.

The final output layer uses a **sigmoid activation function** to determine whether the MRI image contains a tumor or not.

## Model Evaluation

The performance of the model is evaluated using training metrics such as:

- Accuracy
- Loss curves
- Confusion matrix

These metrics help analyze how well the model distinguishes between tumor and non-tumor MRI images.

## Project Structure

```
Brain-Tumor-Detection-CNN
│
├── cnn_brain_tumor_classifier.py
├── predict_tumor.py
├── evaluate_best_model.py
├── unet_model.py
├── generate_unet_diagram.py
│
├── models_new/
├── plots/
├── results/
│
├── Brain Tumor Detection.ipynb
├── Data Augmentation.ipynb
│
├── requirements.txt
├── README.md
└── LICENSE
```

## How to Run

Install the required dependencies:


pip install -r requirements.txt


Run the prediction script:


python predict_tumor.py <path_to_image>


## Future Improvements

Future work may include training the model on larger MRI datasets, improving the network architecture, and applying segmentation techniques to detect the exact tumor region within the brain image.
