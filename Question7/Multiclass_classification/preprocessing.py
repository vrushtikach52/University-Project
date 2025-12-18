import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

# Loading the dataset
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, '..', '..', 'dataset', 'training_solutions_rev1.csv')

data = pd.read_csv(csv_path)
class_columns = ['Class7.1', 'Class7.2', 'Class7.3']
filtered_df = data[class_columns].copy()
thresholds = [0.5, 0.6, 0.7]
for threshold in thresholds:
   
    # Filtering based on the threshold
    class_7_1 = filtered_df[filtered_df['Class7.1'] >= threshold].copy()
    class_7_2 = filtered_df[filtered_df['Class7.2'] >= threshold].copy()
    class_7_3 = filtered_df[filtered_df['Class7.3'] >= threshold].copy()
    
    # Printing the shape of each class after filtering
    print("Class 7.1 Shape:", class_7_1.shape)
    print("Class 7.2 Shape:", class_7_2.shape)
    print("Class 7.3 Shape:", class_7_3.shape)
    plt.figure(figsize=(6, 4))

    class_counts = pd.Series({
        'Class 7.1': class_7_1.shape[0],
        'Class 7.2': class_7_2.shape[0],
        'Class 7.3': class_7_3.shape[0]
    })

    class_counts.plot(
        kind='bar',
        color='skyblue',
        edgecolor='black'
    )
    plt.title(f'Class Distribution (Q7, Threshold {threshold})', fontsize=12)
    plt.xlabel('Galaxy Class', fontsize=10)
    plt.ylabel('Count', fontsize=10)
    plt.xticks(rotation=0, fontsize=9)
    plt.yticks(fontsize=9)
    plt.grid(axis='y', linestyle='--', alpha=0.6)

    # Saving the plot
    plt.savefig(f'Q7_Classdistri{int(threshold * 100)}.png', dpi=90, bbox_inches='tight')
    plt.show()

   