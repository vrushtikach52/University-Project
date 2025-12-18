import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

# Loading the dataset
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, '..', 'dataset', 'training_solutions_rev1.csv')

data = pd.read_csv(csv_path)
#print("Dataset Shape:", data.shape)
#print("Column Names:", data.columns)
#print("\nMissing Values:\n", data.isnull().sum())
#print("\nDataset Summary:\n", data.describe())
# Class distribution visualization
class_columns = ['Class9.1', 'Class9.2', 'Class9.3']
filtered_df = data[class_columns].copy()
thresholds = [0.5, 0.6, 0.7]
for threshold in thresholds:
   
    # Filtering based on the threshold
    class_9_1 = filtered_df[filtered_df['Class9.1'] >= threshold].copy()
    class_9_2 = filtered_df[filtered_df['Class9.2'] >= threshold].copy()
    class_9_3 = filtered_df[filtered_df['Class9.3'] >= threshold].copy()
    
    # Print the shape of each class after filtering
    print("Class 9.1 Shape:", class_9_1.shape)
    print("Class 9.2 Shape:", class_9_2.shape)
    print("Class 9.3 Shape:", class_9_3.shape)
   
    # Plot distribution for the threshold
   
    filtered_df.sum().plot(kind='bar', title=f'Class Distribution Threshold {threshold}')
    plt.xlabel('Galaxy Class')
    plt.ylabel('Total Count')
    img_name = f"Class Distribution of Question 9 {threshold} threshold.png"
    plt.savefig(img_name)
    plt.show()
