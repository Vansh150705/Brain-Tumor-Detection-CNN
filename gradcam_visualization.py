import os
import argparse
import cv2
import imutils
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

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
    
    # Create the brain mask
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [c], -1, 255, -1)
    cropped_mask = mask[extTop[1]:extBot[1], extLeft[0]:extRight[0]]
    
    return new_image, cropped_mask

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

def make_gradcam_plus_heatmap(img_array, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_array)
        class_channel = preds[:, 0]

    grads = tape.gradient(class_channel, conv_outputs)
    
    # Grad-CAM++ formulation using exponential gradients as weights approximation 
    # to bypass 2nd-order derivatives when MaxPool layers are present
    grads_power_2 = grads ** 2
    grads_power_3 = grads_power_2 * grads

    # sum_a sum_b A_ab == tf.reduce_sum(conv_outputs, axis=(0, 1, 2))
    # Or for a single image: tf.reduce_sum(conv_outputs[0], axis=(0, 1))
    sum_activations = tf.reduce_sum(conv_outputs, axis=(0, 1, 2))
    
    alpha_denom = 2.0 * grads_power_2 + sum_activations * grads_power_3
    # Prevent division by zero
    alpha_denom = tf.where(alpha_denom != 0.0, alpha_denom, tf.keras.backend.epsilon())
    
    alphas = grads_power_2 / alpha_denom
    
    # Weights are sum of alpha * relu(grads)
    weights = tf.maximum(grads, 0.0)
    alphas_thresholding = tf.reduce_sum(weights * alphas, axis=(0, 1, 2))

    # Calculate heatmap
    last_conv_layer_output = conv_outputs[0]
    heatmap = last_conv_layer_output @ alphas_thresholding[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def save_and_display_tumor_highlight(original_img, heatmap, brain_mask_normalized, output_path="results/tumor_highlight.png"):
    # Resize heatmap to match the original image size
    heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
    
    # Multiply heatmap with brain mask to remove skull edges
    heatmap_masked = heatmap_resized * brain_mask_normalized
    
    # Apply Gaussian blur to smooth the masked heatmap
    heatmap_blurred = cv2.GaussianBlur(heatmap_masked, (15, 15), 0)
    
    # Normalize the smoothed heatmap to the range 0-1
    heatmap_normalized = (heatmap_blurred - np.min(heatmap_blurred)) / (np.max(heatmap_blurred) - np.min(heatmap_blurred) + 1e-8)
    
    # Extract grayscale intensity of the original MRI and normalize
    gray_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    gray_normalized = gray_img.astype(np.float32) / 255.0
    
    # Combine heatmap with grayscale MRI intensity to restrict to bright regions
    combined_map = heatmap_normalized * gray_normalized
    combined_map_normalized = (combined_map - np.min(combined_map)) / (np.max(combined_map) - np.min(combined_map) + 1e-8)
    combined_8bit = (combined_map_normalized * 255).astype(np.uint8)
    
    # Apply Otsu's thresholding
    _, binary_mask = cv2.threshold(combined_8bit, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Apply morphological opening and closing to remove noise
    kernel = np.ones((5, 5), np.uint8)
    opening = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # Find connected components and keep the largest one (excluding background)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closing, connectivity=8)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        final_mask = (labels == largest_label)
    else:
        final_mask = np.zeros_like(closing, dtype=bool)

    # Create an overlay image based on the original image
    overlay = original_img.copy()
    
    # Apply color highlight (Green in BGR) to the masked region
    color = np.array([0, 255, 0], dtype=np.float32)
    
    alpha = 0.5
    for c in range(3):
        overlay[:, :, c] = np.where(final_mask,
                                    original_img[:, :, c] * (1 - alpha) + color[c] * alpha,
                                    original_img[:, :, c])
        
    if not os.path.exists("results"):
        os.makedirs("results")
        
    cv2.imwrite(output_path, overlay.astype(np.uint8))
    print(f"Tumor highlight saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Generate Grad-CAM for MRI image.")
    parser.add_argument('image_path', nargs='?', default=None, type=str, help='Path to the MRI image file')
    parser.add_argument('--model', type=str, default=None, help='Path to the .keras model to use.')
    parser.add_argument('--layer', type=str, default=None, help='Name of the last convolutional layer (default: auto).')
    args = parser.parse_args()

    # Require image_path unless testing
    image_path = args.image_path
    if not image_path:
        default_img = 'yes/Y1.jpg'
        if os.path.exists(default_img):
            image_path = default_img
            print(f"No image provided, using default: {image_path}")
        else:
            parser.error("image_path is required.")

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
    
    target_layer_name = args.layer
    if target_layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                target_layer_name = layer.name
                break
        if target_layer_name:
            print(f"Automatically selected target layer: {target_layer_name}")
        else:
            print("Error: No Conv2D layers found in the model.")
            return
    else:
        try:
            model.get_layer(target_layer_name)
        except ValueError:
            print(f"Error: Layer '{target_layer_name}' not found in the model.")
            print("Available Conv2D layers:")
            for layer in model.layers:
                if isinstance(layer, tf.keras.layers.Conv2D):
                    print(f" - {layer.name}")
            return

    print(f"Processing image: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not read the image file.")
        return

    # Presegmentation
    image_cropped, brain_mask = crop_brain_contour(image)
    image_resized = cv2.resize(image_cropped, dsize=(240, 240), interpolation=cv2.INTER_CUBIC)
    
    # Process the brain mask
    brain_mask_resized = cv2.resize(brain_mask, dsize=(240, 240), interpolation=cv2.INTER_NEAREST)
    brain_mask_normalized = (brain_mask_resized > 0).astype(np.float32)
    
    # Scale image matching model format
    image_scaled = image_resized / 255.0
    X = np.expand_dims(image_scaled, axis=0)

    # Generate prediction
    preds = model.predict(X)
    prob = preds[0][0]
    print(f"Tumor Probability: {prob:.4f}")
    
    # Generate Heatmap with Grad-CAM++
    heatmap = make_gradcam_plus_heatmap(X, model, target_layer_name)

    # Display and save
    save_and_display_tumor_highlight(image_resized, heatmap, brain_mask_normalized)
    
    print("Done. Check the results/ directory for tumor_highlight.png")

if __name__ == '__main__':
    main()
