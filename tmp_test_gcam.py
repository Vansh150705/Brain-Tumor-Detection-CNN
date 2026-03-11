import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import os

def find_model():
    models_dir = 'c:/Users/vansh/OneDrive/Desktop/Brain-Tumor-Detection/models_new'
    models = sorted([f for f in os.listdir(models_dir) if f.endswith('.keras')])
    return os.path.join(models_dir, models[-1])

model = load_model(find_model())
grad_model = tf.keras.models.Model(
    [model.inputs], [model.get_layer('conv1').output, model.output]
)

img = np.random.rand(1, 240, 240, 3).astype('float32')

try:
    with tf.GradientTape(persistent=True) as tape1:
        tape1.watch(img)
        with tf.GradientTape(persistent=True) as tape2:
            tape2.watch(img)
            with tf.GradientTape(persistent=True) as tape3:
                tape3.watch(img)
                conv_out, preds = grad_model(img)
                loss = preds[:, 0]
            grads = tape3.gradient(loss, conv_out)
            print("First deriv ok")
        grads2 = tape2.gradient(grads, conv_out)
        print("Second deriv ok")
    grads3 = tape1.gradient(grads2, conv_out)
    print("Third deriv ok")
except Exception as e:
    print("Error:", e)
