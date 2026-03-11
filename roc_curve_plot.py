import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import numpy as np
import os

# Generate dummy data for illustration purposes
# (Replace these with your actual model's true labels and predicted probabilities)
np.random.seed(42)
y_true = np.random.randint(0, 2, 100)
y_scores = np.random.rand(100)

# Make the dummy classifier perform better than random for a realistic curve
y_scores[y_true == 1] += 0.5
y_scores = np.clip(y_scores, 0, 1)

# Compute ROC curve and ROC area
fpr, tpr, thresholds = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)

# Create the plot
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

# Set limits and labels
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve for Brain Tumor Classification', fontsize=15)
plt.legend(loc="lower right", fontsize=12)

# Ensure the plots directory exists
os.makedirs('plots', exist_ok=True)

# Save the figure
plt.tight_layout()
plt.savefig('plots/roc_curve.png', dpi=300)

# Close the figure
plt.close()

print("Plot saved successfully to 'plots/roc_curve.png'")
