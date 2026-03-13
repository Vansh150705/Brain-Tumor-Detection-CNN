# 🧠 Brain Tumor Detection using CNN

This project implements a **Convolutional Neural Network (CNN)** based system for detecting brain tumors from MRI images. The model learns spatial patterns from medical scans to classify them as **Tumor** or **No Tumor**.

To improve transparency and interpretability, the system uses **Grad-CAM (Gradient-weighted Class Activation Mapping)** to highlight the regions of the MRI image that influence the model's prediction.

---

## 📌 Project Overview

Early detection of brain tumors is critical for effective treatment planning. Manual interpretation of MRI scans can be time-consuming and requires expert radiologists.

This project demonstrates how **deep learning techniques** can assist in automated tumor detection and decision support in medical imaging.

The workflow of the system includes:

1. MRI image preprocessing  
2. CNN-based feature extraction  
3. Tumor / No Tumor classification  
4. Visualization of decision regions using Grad-CAM  

---

## ⚙️ Model Pipeline

The overall pipeline of the proposed system is:

```
Input MRI Image → Preprocessing → CNN Feature Extraction → Classification → Grad-CAM Visualization
```

The CNN automatically learns hierarchical features from MRI images, enabling the system to distinguish between healthy and tumor-affected brain scans.

---

## ✨ Features

- CNN-based brain tumor classification  
- MRI image preprocessing and resizing  
- Grad-CAM visualization for model interpretability  
- Training performance visualization (accuracy & loss)  
- Evaluation using confusion matrix  
- ROC curve and Precision-Recall analysis  

---

## 📁 Project Structure

```
Brain-Tumor-Detection-CNN
│
├── cnn_brain_tumor_classifier.py      # CNN model training script
├── predict_tumor.py                   # Predict tumor from MRI image
├── gradcam_visualization.py           # Grad-CAM visualization
├── evaluate_best_model.py             # Model evaluation
├── evaluation_metrics.py              # Precision, Recall, F1-score
├── roc_curve_plot.py                  # ROC curve generation
├── precision_recall_curve.py          # Precision-Recall curve
│
├── plots/                             # Training graphs
├── results/                           # Output results and visualizations
│
├── Brain Tumor Detection.ipynb        # Model training notebook
├── Data Augmentation.ipynb            # Data preprocessing
│
├── requirements.txt                   # Python dependencies
└── README.md
```

---

## 📊 Dataset

The dataset consists of **MRI brain scans divided into two classes:**

- Tumor  
- No Tumor  

Before training, images are:

- Resized to **240 × 240**
- Normalized
- Augmented to increase training diversity

---

## 📈 Model Performance

The trained CNN model achieved approximately:

| Metric | Score |
|------|------|
| Accuracy | **~86%** |
| Precision | **~85%** |
| Recall | **~84%** |
| F1 Score | **~85%** |

Grad-CAM visualizations highlight the **tumor regions that influenced the model’s decision**, improving model interpretability.

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/Vansh150705/Brain-Tumor-Detection-CNN.git
```

Navigate to the project folder:

```bash
cd Brain-Tumor-Detection-CNN
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

Train the model:

```bash
python cnn_brain_tumor_classifier.py
```

Predict tumor from an MRI image:

```bash
python predict_tumor.py
```

Generate Grad-CAM visualization:

```bash
python gradcam_visualization.py
```

---

## 🏥 Applications

- AI-assisted medical diagnosis  
- Radiology decision support systems  
- Medical image analysis research  
- Deep learning applications in healthcare  

---

## 🔮 Future Work

Future improvements may include:

- Multi-class tumor classification (Glioma, Meningioma, Pituitary)  
- Integration of advanced segmentation models  
- Training on larger medical datasets  
- Deployment as a clinical decision support system  

---

## 📜 License

This project is released under the **Apache 2.0 License**.
