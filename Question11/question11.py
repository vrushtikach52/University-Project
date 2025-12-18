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
class_columns = ['Class11.1', 'Class11.2', 'Class11.3','Class11.4', 'Class11.5', 'Class11.6']
filtered_df = data[class_columns].copy()
thresholds = [0.5, 0.6, 0.7]
for threshold in thresholds:
   
    # Filtering based on the threshold
    class_11_1 = filtered_df[filtered_df['Class11.1'] >= threshold].copy()
    class_11_2 = filtered_df[filtered_df['Class11.2'] >= threshold].copy()
    class_11_3 = filtered_df[filtered_df['Class11.3'] >= threshold].copy()
    class_11_4 = filtered_df[filtered_df['Class11.4'] >= threshold].copy()
    class_11_5 = filtered_df[filtered_df['Class11.5'] >= threshold].copy()
    class_11_6 = filtered_df[filtered_df['Class11.6'] >= threshold].copy()
    
    # Print the shape of each class after filtering
    print("Class 11.1 Shape:", class_11_1.shape)
    print("Class 11.2 Shape:", class_11_2.shape)
    print("Class 11.3 Shape:", class_11_3.shape)
    print("Class 11.4 Shape:", class_11_4.shape)
    print("Class 11.5 Shape:", class_11_5.shape)
    print("Class 11.6 Shape:", class_11_6.shape)
    
    # Plot distribution for the threshold
   
    filtered_df.sum().plot(kind='bar', title=f'Class Distribution Threshold {threshold}')
    plt.xlabel('Galaxy Class')
    plt.ylabel('Total Count')
    img_name = f"Class Distribution of Question 11 {threshold} threshold.png"
    plt.savefig(img_name)
    plt.show()
