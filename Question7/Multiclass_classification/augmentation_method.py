import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc

import timm

base_dir = os.path.dirname(os.path.abspath(__file__))

# Loading the main dataset
data_path = os.path.join(base_dir, '..', '..', 'dataset', 'training_solutions_rev1.csv')
data = pd.read_csv(data_path)

# Loading the smooth data
smooth_path = os.path.join(base_dir, '..', '..', 'Question1', 'Smooth_df.csv')
smooth_data = pd.read_csv(smooth_path)

image_dir = os.path.join(base_dir, '..', '..', 'dataset', 'images_training_rev1')
cropped_image_dir = 'cropped_image_dir'
os.makedirs(cropped_image_dir, exist_ok=True)

# ---- LOAD DATA ----
data = pd.read_csv(data_path)
smooth_data = pd.read_csv(smooth_path)
class_columns = ['Class7.1', 'Class7.2', 'Class7.3']

# ---- FILTER DATA ----
final_df = pd.merge(smooth_data[['GalaxyID']], data[['GalaxyID'] + class_columns], on='GalaxyID', how='inner')
class_probs = final_df[class_columns].values
max_indices = class_probs.argmax(axis=1)
max_probs = class_probs[np.arange(len(class_probs)), max_indices]
mask = max_probs >= 0.5

filtered_ids = final_df['GalaxyID'].values[mask]
filtered_classes = max_indices[mask]
filtered_df = pd.DataFrame({'GalaxyID': filtered_ids, 'Predicted_Class': filtered_classes})

class_mapping = {0: 'Class7.1', 1: 'Class7.2', 2: 'Class7.3'}
filtered_df['Class_Label'] = filtered_df['Predicted_Class'].map(class_mapping)

print("\nCounts per predicted class after mapping:")
print(filtered_df['Predicted_Class'].value_counts())

# ---- DATA AUGMENTATION BALANCING ----

def center_crop(img, target_size=(224, 224)):
    width, height = img.size
    new_width, new_height = target_size
    left = (width - new_width) / 2
    top = (height - new_height) / 2
    right = (width + new_width) / 2
    bottom = (height + new_height) / 2
    return img.crop((left, top, right, bottom))

augmentation = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(degrees=30),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
])

max_count = filtered_df['Predicted_Class'].value_counts().max()
dfs = []

for cls in [0, 1, 2]:
    cls_df = filtered_df[filtered_df['Predicted_Class'] == cls].copy()
    n_to_add = max_count - len(cls_df)
    new_rows = []
    # Augment for minority classes
    if n_to_add > 0:
        samples = cls_df.sample(n=n_to_add, replace=True, random_state=42)
        for i, (_, row) in enumerate(samples.iterrows()):
            orig_id = str(row['GalaxyID'])
            aug_id = f"{orig_id}_aug_{i}"
            image_path = os.path.join(image_dir, f"{orig_id}.jpg")
            cropped_image_path = os.path.join(cropped_image_dir, f"{aug_id}.jpg")
            if os.path.exists(image_path):
                img = Image.open(image_path)
                img = center_crop(img)
                img = augmentation(img)
                img.save(cropped_image_path)
                new_rows.append({
                    'GalaxyID': aug_id,
                    'Predicted_Class': cls,
                    'Class_Label': class_mapping[cls]
                })
    for idx, row in cls_df.iterrows():
        orig_id = str(row['GalaxyID'])
        image_path = os.path.join(image_dir, f"{orig_id}.jpg")
        cropped_image_path = os.path.join(cropped_image_dir, f"{orig_id}.jpg")
        if os.path.exists(image_path) and not os.path.exists(cropped_image_path):
            img = Image.open(image_path)
            img = center_crop(img)
            img.save(cropped_image_path)
    if new_rows:
        cls_df = pd.concat([cls_df, pd.DataFrame(new_rows)], ignore_index=True)
    dfs.append(cls_df)

balanced_df = pd.concat(dfs).sample(frac=1, random_state=42).reset_index(drop=True)

print("\nClass counts after balancing (with data augmentation):")
print(balanced_df['Predicted_Class'].value_counts())

# ---- REMOVING MISSING IMAGES  ----
galaxy_id_list = balanced_df['GalaxyID'].astype(str).tolist()
valid_ids = []
for gid in galaxy_id_list:
    img_path = os.path.join(cropped_image_dir, f"{gid}.jpg")
    if os.path.exists(img_path):
        valid_ids.append(gid)
balanced_df = balanced_df[balanced_df['GalaxyID'].astype(str).isin(valid_ids)].reset_index(drop=True)

train_df, test_df = train_test_split(
    balanced_df,
    test_size=0.2,
    stratify=balanced_df['Predicted_Class'],
    random_state=42
)

class GalaxyDataset(Dataset):
    def __init__(self, dataframe, image_dir):
        self.df = dataframe.reset_index(drop=True)
        self.image_dir = image_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        galaxy_id = str(self.df.iloc[idx]['GalaxyID'])
        class_label = self.df.iloc[idx]['Predicted_Class']
        img_path = os.path.join(self.image_dir, f"{galaxy_id}.jpg")
        image = Image.open(img_path).convert("RGB")
        image = np.array(image)
        image = np.transpose(image, (2, 0, 1))  # C, H, W
        image = torch.from_numpy(image).float()
        return image, class_label

# ---- DATA LOADERS ----
train_dataset = GalaxyDataset(train_df, cropped_image_dir)
test_dataset = GalaxyDataset(test_df, cropped_image_dir)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# -------------------------
# Model/training
# -------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cnn_train_epoch_accs, pit_train_epoch_accs, deit_train_epoch_accs = [], [], []
cnn_train_epoch_losses, pit_train_epoch_losses, deit_train_epoch_losses = [], [], []
cnn_test_accuracies, pit_test_accuracies, deit_test_accuracies = [], [], []
all_confusion_matrices = []

class CNNModel(nn.Module):
    def __init__(self, num_classes=3):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(64 * 56 * 56, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 56 * 56)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model_cnn = CNNModel().to(device)
optimizer = torch.optim.Adam(model_cnn.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

def train_model(model, train_loader, optimizer, criterion, num_epoch=5):
    model.train()
    train_losses, train_accuracies = [], []
    epoch_times = []
    for epoch in range(num_epoch):
        total_loss = 0
        correct = 0
        total = 0

        start_time = time.time()
        for images, labels in tqdm(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels.long())
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
        avg_loss = total_loss / len(train_loader)
        accuracy = 100 * correct / total
        train_losses.append(avg_loss)
        train_accuracies.append(accuracy)
    
        epoch_duration = time.time() - start_time
        epoch_times.append(epoch_duration)
    
        print(f'Epoch [{epoch+1}/{num_epoch}], Train_Loss: {avg_loss:.4f}, Train_Accuracy: {accuracy:.2f}%, Time: {epoch_duration:.2f} seconds')
    return model, epoch_times, train_accuracies, train_losses
    

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def evaluate_model(model, test_loader, criterion):
    
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_labels = []
    all_predictions, all_probs = [], []
    start_time = time.time()
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels.long())
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())  
            all_probs.extend(F.softmax(outputs, dim=1)[:, 1].cpu().numpy())

    avg_loss = total_loss / len(test_loader)
    accuracy = 100 * correct / total
    end_time = time.time()
    epoch_duration = end_time - start_time
    print(f'Test_Loss: {avg_loss:.4f}, Test_Accuracy: {accuracy:.2f}%, Time: {epoch_duration:.2f} seconds')
    
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)

    print(f"Labels: {all_labels.shape}, Predictions: {all_predictions.shape}")
    
    cm = confusion_matrix(all_labels, all_predictions)
    print("\n Confusion Matrix: ", cm)

    return avg_loss, accuracy, np.array(all_labels), np.array(all_predictions), np.array(all_probs), cm


# === CNN MODEL TRAINING ===
print("\n=== CNN Model ===")
num_trials = 3
for i in range(num_trials):
    print(f"\n {i+1}/{num_trials}")
    model_cnn = CNNModel().to(device)
    optimizer = torch.optim.Adam(model_cnn.parameters(), lr=0.001)
    model_cnn, _, train_accuracies, train_losses = train_model(model_cnn, train_loader, optimizer, criterion)
    _, test_accuracy_cnn, _, _, _, cm = evaluate_model(model_cnn, test_loader, criterion)
    cnn_train_epoch_accs.append(train_accuracies)
    cnn_train_epoch_losses.append(train_losses)
    cnn_test_accuracies.append(test_accuracy_cnn)
    
    all_confusion_matrices.append(cm)
    print(f"  CNN Trial-{i+1} | Train Acc Mean: {np.mean(train_accuracies):.2f}, Std: {np.std(train_accuracies):.2f} | Loss Mean: {np.mean(train_losses):.4f}, Std: {np.std(train_losses):.4f}")


# Loading PiT model
model_pit = timm.create_model('pit_ti_224', pretrained=True)
num_classes = len(train_dataset.df["Predicted_Class"].unique())
model_pit.head = nn.Linear(model_pit.head.in_features, num_classes)
model_pit = model_pit.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model_pit.parameters(), lr=1e-4)
# === PiT MODEL TRAINING ===
print("\n=== PiT Model ===")
num_trials = 3
for i in range(num_trials):
    print(f"\n {i+1}/{num_trials}")
    optimizer = torch.optim.Adam(model_pit.parameters(), lr=1e-4)
    model_pit, _, train_accuracies, train_losses = train_model(model_pit, train_loader, optimizer, criterion)
    _, test_accuracy_pit, _, _, _, cm = evaluate_model(model_pit, test_loader, criterion)
    pit_train_epoch_accs.append(train_accuracies)
    pit_train_epoch_losses.append(train_losses)
    pit_test_accuracies.append(test_accuracy_pit)
    
    all_confusion_matrices.append(cm)
    print(f"  PiT Trial-{i+1} | Train Acc Mean: {np.mean(train_accuracies):.2f}, Std: {np.std(train_accuracies):.2f} | Loss Mean: {np.mean(train_losses):.4f}, Std: {np.std(train_losses):.4f}")

#Loading DEiT Model
model_deit = timm.create_model('deit_tiny_patch16_224', pretrained=True)

num_classes = len(train_dataset.df["Predicted_Class"].unique())
model_deit.head = nn.Linear(model_deit.head.in_features, num_classes)
model_deit = model_deit.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model_deit.parameters(), lr=1e-4)
# === DEiT MODEL TRAINING ===
print("\n=== DEiT Model ===")
num_trials = 3
for i in range(num_trials):
    print(f"\n {i+1}/{num_trials}")
    optimizer = torch.optim.Adam(model_deit.parameters(), lr=1e-4)
    model_deit, _, train_accuracies, train_losses = train_model(model_deit, train_loader, optimizer, criterion)
    _, test_accuracy_deit, _, _, _, cm = evaluate_model(model_deit, test_loader, criterion)
    deit_train_epoch_accs.append(train_accuracies)
    deit_train_epoch_losses.append(train_losses)
    deit_test_accuracies.append(test_accuracy_deit)
    
    all_confusion_matrices.append(cm)
    print(f"  DEiT Trial-{i+1} | Train Acc Mean: {np.mean(train_accuracies):.2f}, Std: {np.std(train_accuracies):.2f} | Loss Mean: {np.mean(train_losses):.4f}, Std: {np.std(train_losses):.4f}")


# COMPUTING MEAN AND STD FOR TRAIN/TEST ACCURACY AND TRAIN LOSS 
def compute_mean_std(data_lists):
    return [np.mean(lst) for lst in data_lists], [np.std(lst) for lst in data_lists]

# Train Accuracy
cnn_train_means, cnn_train_stds = compute_mean_std(cnn_train_epoch_accs)
pit_train_means, pit_train_stds = compute_mean_std(pit_train_epoch_accs)
deit_train_means, deit_train_stds = compute_mean_std(deit_train_epoch_accs)

# Test Accuracy
cnn_test_means, cnn_test_stds = compute_mean_std([[acc] for acc in cnn_test_accuracies])
pit_test_means, pit_test_stds = compute_mean_std([[acc] for acc in pit_test_accuracies])
deit_test_means, deit_test_stds = compute_mean_std([[acc] for acc in deit_test_accuracies])

# Train Loss
cnn_loss_means, cnn_loss_stds = compute_mean_std(cnn_train_epoch_losses)
pit_loss_means, pit_loss_stds = compute_mean_std(pit_train_epoch_losses)
deit_loss_means, deit_loss_stds = compute_mean_std(deit_train_epoch_losses)

# === PLOTTING MEAN ± STD OF TRAIN/TEST ACCURACY AND TRAIN LOSS PER TRIAL ===
labels = ['Trial 1', 'Trial 2', 'Trial 3']
x = np.arange(len(labels))
width = 0.25

fig, axs = plt.subplots(1, 3, figsize=(18, 6))

# Train Accuracy Plot
axs[0].bar(x - width, cnn_train_means, width, yerr=cnn_train_stds, capsize=6, label='CNN')
axs[0].bar(x, pit_train_means, width, yerr=pit_train_stds, capsize=6, label='PiT')
axs[0].bar(x + width, deit_train_means, width, yerr=deit_train_stds, capsize=6, label='DEiT')
axs[0].set_title('Train Accuracy per Trial (Mean ± Std)')
axs[0].set_xticks(x)
axs[0].set_xticklabels(labels)
axs[0].set_ylabel('Accuracy (%)')
axs[0].legend()
axs[0].grid(True)

# Test Accuracy Plot
axs[1].bar(x - width, cnn_test_means, width, yerr=cnn_test_stds, capsize=6, label='CNN')
axs[1].bar(x, pit_test_means, width, yerr=pit_test_stds, capsize=6, label='PiT')
axs[1].bar(x + width, deit_test_means, width, yerr=deit_test_stds, capsize=6, label='DEiT')
axs[1].set_title('Test Accuracy per Trial (Mean ± Std)')
axs[1].set_xticks(x)
axs[1].set_xticklabels(labels)
axs[1].set_ylabel('Accuracy (%)')
axs[1].legend()
axs[1].grid(True)

# Train Loss Plot
axs[2].bar(x - width, cnn_loss_means, width, yerr=cnn_loss_stds, capsize=6, label='CNN')
axs[2].bar(x, pit_loss_means, width, yerr=pit_loss_stds, capsize=6, label='PiT')
axs[2].bar(x + width, deit_loss_means, width, yerr=deit_loss_stds, capsize=6, label='DEiT')
axs[2].set_title('Train Loss per Trial (Mean ± Std)')
axs[2].set_xticks(x)
axs[2].set_xticklabels(labels)
axs[2].set_ylabel('Loss')
axs[2].legend()
axs[2].grid(True)

plt.tight_layout()
plt.savefig('multiclass_withAug')
plt.show()


# Exporting test accuracies
test_accuracies_aug = {
    "cnn": cnn_test_accuracies,
    "pit": pit_test_accuracies,
    "deit": deit_test_accuracies
}

__all__ = ['test_accuracies_aug']