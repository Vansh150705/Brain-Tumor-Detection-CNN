import os
import cv2
import imutils
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Fix paths depending on existence
if os.path.exists('augmented data'):
    augmented_path = 'augmented data'
elif os.path.exists('augmented'):
    augmented_path = 'augmented'
else:
    print("Could not find augmented data directory.")
    exit(1)

augmented_yes = os.path.join(augmented_path, 'yes')
augmented_no = os.path.join(augmented_path, 'no')

IMG_WIDTH, IMG_HEIGHT = (240, 240)

def crop_brain_contour(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)
    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    c = max(cnts, key=cv2.contourArea)
    extLeft = tuple(c[c[:, :, 0].argmin()][0])
    extRight = tuple(c[c[:, :, 0].argmax()][0])
    extTop = tuple(c[c[:, :, 1].argmin()][0])
    extBot = tuple(c[c[:, :, 1].argmax()][0])
    return image[extTop[1]:extBot[1], extLeft[0]:extRight[0]]

def load_data(dir_list, image_size):
    X = []
    y = []
    image_width, image_height = image_size
    for directory in dir_list:
        if not os.path.exists(directory):
            continue
        for filename in os.listdir(directory):
            image = cv2.imread(os.path.join(directory, filename))
            if image is None:
                continue
            image = crop_brain_contour(image)
            image = cv2.resize(image, dsize=(image_width, image_height), interpolation=cv2.INTER_CUBIC)
            image = image / 255.
            X.append(image)
            if directory[-3:] == 'yes':
                y.append([1])
            else:
                y.append([0])
    X = np.array(X)
    y = np.array(y)
    X, y = shuffle(X, y, random_state=42)
    return X, y

def split_data(X, y, test_size=0.3):
    X_train, X_test_val, y_train, y_test_val = train_test_split(X, y, test_size=test_size, random_state=42)
    X_test, X_val, y_test, y_val = train_test_split(X_test_val, y_test_val, test_size=0.5, random_state=42)
    return X_train, y_train, X_val, y_val, X_test, y_test

print("1. Loading and preprocessing data...")
X, y = load_data([augmented_yes, augmented_no], (IMG_WIDTH, IMG_HEIGHT))
if len(X) == 0:
    print("No data loaded. Check paths.")
    exit(1)

_, _, _, _, X_test, y_test = split_data(X, y, test_size=0.3)
print(f"Test dataset shape: X_test={X_test.shape}, y_test={y_test.shape}")

print("\n2. Loading the trained model from models_new folder...")
models_dir = 'models_new'
if os.path.exists(models_dir) and len(os.listdir(models_dir)) > 0:
    models = [f for f in os.listdir(models_dir) if f.endswith('.keras')]
    models.sort(key=lambda x: os.path.getmtime(os.path.join(models_dir, x))) # Get the most recently modified model
    if not models:
        print("No .keras models found.")
        exit(1)
    
    # Try finding the best model by val accuracy if present
    def get_val_acc(filename):
        parts = filename.replace('.keras', '').split('-')
        try:
            return float(parts[-1])
        except ValueError:
            return 0.0

    models_with_acc = sorted(models, key=get_val_acc)
    best_model_path = os.path.join(models_dir, models_with_acc[-1])
    
    print(f"Loading model: {best_model_path}")
    model = load_model(best_model_path)
else:
    print("models_new directory empty or missing.")
    exit(1)

print("\n3. Generating predictions on test dataset...")
y_test_prob = model.predict(X_test)

print("\n4. Converting prediction probabilities into binary labels (threshold = 0.5)...")
y_test_pred = np.where(y_test_prob > 0.5, 1, 0)

print("\n5. Computing metrics...")
acc = accuracy_score(y_test, y_test_pred)
prec = precision_score(y_test, y_test_pred)
rec = recall_score(y_test, y_test_pred)
f1 = f1_score(y_test, y_test_pred)

print("\n6. Evaluation Results:")
print(f"Accuracy:  {acc * 100:.2f}%")
print(f"Precision: {prec * 100:.2f}%")
print(f"Recall:    {rec * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=['No Tumor (0)', 'Tumor (1)']))

print("\n7. Displaying the confusion matrix...")
cm = confusion_matrix(y_test, y_test_pred)
print("Confusion Matrix:")
print(cm)

# Optionally plot the confusion matrix too
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Tumor', 'Tumor'], yticklabels=['No Tumor', 'Tumor'])
plt.title('Test Dataset Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

os.makedirs('plots', exist_ok=True)
plt.savefig('plots/evaluation_confusion_matrix.png')
plt.close()
print("\nConfusion matrix plot saved to plots/evaluation_confusion_matrix.png")
