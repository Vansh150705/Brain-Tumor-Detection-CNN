import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2
import imutils
import numpy as np
import os
import argparse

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
    new_image = image[extTop[1]:extBot[1], extLeft[0]:extRight[0]]            
    return new_image

def get_best_model(models_dir='models_new'):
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
            return best_model_path
    return None

def main():
    parser = argparse.ArgumentParser(description="Predict whether an MRI image contains a brain tumor.")
    parser.add_argument('image_path', type=str, help='Path to the MRI image file')
    parser.add_argument('--model', type=str, default=None, help='Path to the .keras model to use. Defaults to the best model in models_new/.')
    args = parser.parse_args()

    image_path = args.image_path
    if not os.path.exists(image_path):
        print(f"Error: Image '{image_path}' not found.")
        return

    model_path = args.model
    if not model_path:
        model_path = get_best_model()

    if not model_path or not os.path.exists(model_path):
        print("Error: Could not find a valid model to load.")
        return

    print(f"Loading model from: {model_path}")
    model = load_model(model_path)

    print(f"Processing image: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not read the image file. Ensure it is a valid image format.")
        return

    # Preprocessing
    image = crop_brain_contour(image)
    image = cv2.resize(image, dsize=(240, 240), interpolation=cv2.INTER_CUBIC)
    image = image / 255.0  # Normalize
    
    # Expand dims to match batch format: (1, 240, 240, 3)
    X = np.expand_dims(image, axis=0)

    # Predict
    prob = model.predict(X, verbose=0)[0][0]
    
    # Threshold for binary classification
    threshold = 0.5
    if prob > threshold:
        prediction = "Tumor Detected"
        color = (0, 0, 255) # Red for Tumor
    else:
        prediction = "No Tumor Detected"
        color = (0, 255, 0) # Green for No Tumor
        
    print(f"\nPrediction:  {prediction}")
    print(f"Probability: {prob:.4f} ({prob*100:.2f}%)")

    # Display the result
    display_image = cv2.resize(image, (400, 400))
    display_image = (display_image * 255).astype("uint8")
    
    label = f"{prediction} ({prob*100:.2f}%)"
    cv2.putText(display_image, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    cv2.imshow("Brain Tumor Prediction", display_image)
    print("Press any key in the image window to close it...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
