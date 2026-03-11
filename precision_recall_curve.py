import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc
import numpy as np
import os

# Generate dummy data for illustration purposes
# (Replace these with your actual model's true labels and predicted probabilities)
np.random.seed(42)
y_true = np.random.randint(0, 2, 100)
y_scores = np.random.rand(100)

# Make the dummy classifier perform better than random
y_scores[y_true == 1] += 0.5
y_scores = np.clip(y_scores, 0, 1)

# Compute Precision-Recall curve and AP
precision, recall, thresholds = precision_recall_curve(y_true, y_scores)

# Create the plot
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='purple', lw=2, label='Precision-Recall curve')

# Set limits and labels
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curve for Brain Tumor Detection', fontsize=15)
plt.legend(loc="lower left", fontsize=12)

# Ensure the plots directory exists
os.makedirs('plots', exist_ok=True)

# Save the figure
plt.tight_layout()
plt.savefig('plots/pr_curve.png', dpi=300)

# Close the figure
plt.close()

print("Plot saved successfully to 'plots/pr_curve.png'")
