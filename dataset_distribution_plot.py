import matplotlib.pyplot as plt
import os

# Data
datasets = ['Train', 'Validation', 'Test']
counts = [1428, 420, 252]

# Create the bar chart
plt.figure(figsize=(8, 6))
bars = plt.bar(datasets, counts, color=['#4C72B0', '#DD8452', '#55A868'])

# Add labels on top of each bar
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 10, int(yval), ha='center', va='bottom', fontsize=12)

# Add axis labels and title
plt.xlabel('Dataset Split', fontsize=12)
plt.ylabel('Number of Images', fontsize=12)
plt.title('Dataset Distribution', fontsize=15)

# Ensure the plots directory exists
os.makedirs('plots', exist_ok=True)

# Save the figure
plt.tight_layout()
plt.savefig('plots/dataset_split_distribution.png', dpi=300)

# Close the figure
plt.close()

print("Plot saved successfully to 'plots/dataset_split_distribution.png'")
