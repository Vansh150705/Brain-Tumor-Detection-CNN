import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.utils import shuffle
import cv2
import imutils
import numpy as np
import os
from os import listdir

def crop_brain_contour(image, plot=False):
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
    new_image = image[extTop[1]:extBot[1], extLeft[0]:extRight[0]]            
    return new_image

def load_data(dir_list, image_size):
    X = []
    y = []
    image_width, image_height = image_size
    for directory in dir_list:
        if not os.path.exists(directory):
            print(f"Directory not found: {directory}")
            continue
        for filename in listdir(directory):
            image = cv2.imread(os.path.join(directory, filename))
            if image is None:
                continue
            image = crop_brain_contour(image, plot=False)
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

def split_data(X, y, test_size=0.2):
    X_train, X_test_val, y_train, y_test_val = train_test_split(X, y, test_size=test_size, random_state=42)
    X_test, X_val, y_test, y_val = train_test_split(X_test_val, y_test_val, test_size=0.5, random_state=42)
    return X_train, y_train, X_val, y_val, X_test, y_test

def compute_f1_score(y_true, prob):
    y_pred = np.where(prob > 0.5, 1, 0)
    score = f1_score(y_true, y_pred)
    return score

augmented_path = 'augmented data/'
augmented_yes = os.path.join(augmented_path, 'yes')
augmented_no = os.path.join(augmented_path, 'no')

IMG_WIDTH, IMG_HEIGHT = (240, 240)

print("Loading and preprocessing data...")
X, y = load_data([augmented_yes, augmented_no], (IMG_WIDTH, IMG_HEIGHT))
if len(X) == 0:
    print("No data found!")
    exit(1)
    
X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y, test_size=0.3)

print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")

models_dir = 'models_new'
if os.path.exists(models_dir) and len(os.listdir(models_dir)) > 0:
    models = [f for f in os.listdir(models_dir) if f.endswith('.keras')]
    if models:
        def get_val_acc(filename):
            parts = filename.replace('.keras', '').split('-')
            try:
                return float(parts[-1])
            except ValueError:
                return 0.0

        models.sort(key=get_val_acc)
        best_model_path = os.path.join(models_dir, models[-1])
        print(f"\nLoading best model from: {best_model_path}")
        best_model = load_model(filepath=best_model_path)
        
        print("\nEvaluating model on test dataset...")
        loss, acc = best_model.evaluate(x=X_test, y=y_test, verbose=0)
        print(f"Test Loss     = {loss:.4f}")
        print(f"Test Accuracy = {acc:.4f}")

        y_test_prob = best_model.predict(X_test, verbose=0)
        f1score = compute_f1_score(y_test, y_test_prob)
        print(f"F1 Score      = {f1score:.4f}")

        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import confusion_matrix
        
        y_test_pred = np.where(y_test_prob > 0.5, 1, 0)
        cm = confusion_matrix(y_test, y_test_pred)
        
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Tumor', 'Tumor'], yticklabels=['No Tumor', 'Tumor'])
        plt.title('Test Dataset Confusion Matrix (Best Model Evaluation)')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        if not os.path.exists('plots'):
            os.makedirs('plots')
        plt.savefig('plots/confusion_matrix.png')
        plt.close()
        print("Confusion matrix saved to plots/confusion_matrix.png.")
    else:
        print("No .keras models found in models_new")
else:
    print("models_new directory empty or does not exist")
