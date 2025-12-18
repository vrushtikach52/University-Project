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
class_columns = ['Class5.1', 'Class5.2', 'Class5.3','Class5.4']
filtered_df = data[class_columns].copy()
thresholds = [0.5, 0.6, 0.7]
for threshold in thresholds:
   
    # Filtering based on the threshold
    class_5_1 = filtered_df[filtered_df['Class5.1'] >= threshold].copy()
    class_5_2 = filtered_df[filtered_df['Class5.2'] >= threshold].copy()
    class_5_3 = filtered_df[filtered_df['Class5.3'] >= threshold].copy()
    class_5_4 = filtered_df[filtered_df['Class5.4'] >= threshold].copy()
    
    # Print the shape of each class after filtering
    print("Class 5.1 Shape:", class_5_1.shape)
    print("Class 5.2 Shape:", class_5_2.shape)
    print("Class 5.3 Shape:", class_5_3.shape)
    print("Class 5.4 Shape:", class_5_4.shape)
    
    # Plot distribution for the threshold
   
    filtered_df.sum().plot(kind='bar', title=f'Class Distribution Threshold {threshold}')
    plt.xlabel('Galaxy Class')
    plt.ylabel('Total Count')
    img_name = f"Class Distribution of Question 5 {threshold} threshold.png"
    plt.savefig(img_name)
    plt.show()
