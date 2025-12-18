import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.model_selection import train_test_split
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc


base_dir = "/bigdata/users/22096789/wsu-project/group-project-spring-astro-research"
# Loading the dataset
data = pd.read_csv('base_dir/dataset/training_solutions_rev1.csv')
#print("Dataset Shape:", data.shape)
#print("Column Names:", data.columns)
#print("\nMissing Values:\n", data.isnull().sum())
#print("\nDataset Summary:\n", data.describe())
# Class distribution visualization
class_columns = ['Class7.1', 'Class7.2', 'Class7.3']
data[class_columns].sum().plot(kind='bar', title='Class Distribution')
plt.xlabel('Galaxy Class')
plt.ylabel('Total Count')
plt.savefig('Class Distribution of Question 7.png')
plt.show()

threshold = 0.6
filtered_df = data[['GalaxyID'] + class_columns].copy()

# Filtering based on probability threshold
class_7_1 = filtered_df[filtered_df['Class7.1'] >= threshold].copy()
class_7_2 = filtered_df[filtered_df['Class7.2'] >= threshold].copy()
class_7_3 = filtered_df[filtered_df['Class7.3'] >= threshold].copy()
class_7_1['Class'] = 7.1
class_7_2['Class'] = 7.2
class_7_3['Class'] = 7.3
print("Class 7.1 Shape:", class_7_1.shape)
print("Class 7.2 Shape:", class_7_2.shape)
print("Class 7.3 Shape:", class_7_3.shape)

# # Sampling for class7.3
# class_7_3_upsampled = resample(class_7_3,
#                               replace=True,      
#                               n_samples=len(class_7_2),
#                               random_state=42)
# Combining selected classes
galaxy_data = pd.concat([class_7_1.sample(n=4500, random_state=42), class_7_2.sample(n=4500, random_state=42)], ignore_index=True)
class_mapping = {7.1: 0, 7.2: 1}
galaxy_data['converted_class'] = galaxy_data['Class'].map(class_mapping)
print("\nFiltered Data Class Counts:\n", galaxy_data['converted_class'].value_counts())
# Removing IDs of missing images
galaxy_id = galaxy_data['GalaxyID'].astype(str).tolist()
image_dir = 'dataset/images_training_rev1'
cropped_image_dir = 'Question7/cropped_image_dir'
os.makedirs(cropped_image_dir, exist_ok=True)

# Cropping images
def center_crop(img, target_size=(224, 224)):
    width, height = img.size
    new_width, new_height = target_size
    left = (width - new_width) / 2
    top = (height - new_height) / 2
    right = (width + new_width) / 2
    bottom = (height + new_height) / 2
    return img.crop((left, top, right, bottom))

transform = transforms.Compose([
    transforms.Lambda(center_crop),
    transforms.ToTensor()
])

valid_ids = []
for id in galaxy_id:
    image_path = os.path.join(image_dir, f"{id}.jpg")
    if os.path.exists(image_path):
        cropped_image_path = os.path.join(cropped_image_dir, f"{id}.jpg")
        if not os.path.exists(cropped_image_path):
            img = Image.open(image_path)
            transformed_img = transform(img)
            transformed_img_pil = transforms.ToPILImage()(transformed_img)
            transformed_img_pil.save(os.path.join(cropped_image_path))
        valid_ids.append(id)

# Keeping only valid images
galaxy_data = galaxy_data[galaxy_data['GalaxyID'].astype(str).isin(valid_ids)]
galaxy_data

# Splitting into train and test set
train_data, test_data = train_test_split(galaxy_data, test_size=0.2, random_state=42)

class GalaxyDataset(Dataset):
    def __init__(self, dataset, image_dir):
        self.dataset = dataset
        self.image_dir = image_dir

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        galaxy_id = int(self.dataset.iloc[idx]["GalaxyID"])
        class_label = self.dataset.iloc[idx]["converted_class"]
        image_path = os.path.join(self.image_dir, f"{galaxy_id}.jpg")
        image = Image.open(image_path).convert("RGB")
        image = np.array(image)
        image = np.transpose(image, (2, 0, 1))
        image = torch.from_numpy(image).float()
        return image, class_label

train_dataset = GalaxyDataset(train_data, cropped_image_dir)
test_dataset = GalaxyDataset(test_data, cropped_image_dir)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Create lists to store epoch-wise train accuracy and loss results across trials
cnn_train_epoch_accs, pit_train_epoch_accs, deit_train_epoch_accs = [], [], []
cnn_train_epoch_losses, pit_train_epoch_losses, deit_train_epoch_losses = [], [], []
cnn_test_accuracies, pit_test_accuracies, deit_test_accuracies = [], [], []

class CNNModel(nn.Module):
    def __init__(self, num_classes=2):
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

#Update each model loop to store both train and test accuracy
model_cnn = CNNModel().to(device)
optimizer = torch.optim.Adam(model_cnn.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

from tqdm import tqdm
import time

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

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])

    disp.plot(cmap='Blues')
    plt.title("Confusion Matrix")
    plt.show()

    return avg_loss, accuracy, np.array(all_labels), np.array(all_predictions), np.array(all_probs)

# Loss-Accuracy curve
def plot_loss_accuracy(train_losses, train_accuracies):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label="Train Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training Accuracy")
    plt.legend()

    plt.show()

# ROC curve
def plot_roc_curve(y_true, y_probs):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.show()  

# === CNN MODEL TRAINING ===
print("\n=== CNN Model ===")
num_trials = 3
for i in range(num_trials):
    print(f"\n {i+1}/{num_trials}")
    model_cnn = CNNModel().to(device)
    optimizer = torch.optim.Adam(model_cnn.parameters(), lr=0.001)
    model_cnn, _, train_accuracies, train_losses = train_model(model_cnn, train_loader, optimizer, criterion)
    _, test_accuracy_cnn, _, _, _ = evaluate_model(model_cnn, test_loader, criterion)
    cnn_train_epoch_accs.append(train_accuracies)
    cnn_train_epoch_losses.append(train_losses)
    cnn_test_accuracies.append(test_accuracy_cnn)
    print(f"  CNN Trial-{i+1} | Train Acc Mean: {np.mean(train_accuracies):.2f}, Std: {np.std(train_accuracies):.2f} | Loss Mean: {np.mean(train_losses):.4f}, Std: {np.std(train_losses):.4f}")


import timm
from torchvision import transforms
from torch.utils.data import DataLoader

# Loading PiT model
model_pit = timm.create_model('pit_ti_224', pretrained=True)

num_classes = len(train_dataset.dataset["converted_class"].unique())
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
    _, test_accuracy_pit, _, _, _ = evaluate_model(model_pit, test_loader, criterion)
    pit_train_epoch_accs.append(train_accuracies)
    pit_train_epoch_losses.append(train_losses)
    pit_test_accuracies.append(test_accuracy_pit)
    print(f"  PiT Trial-{i+1} | Train Acc Mean: {np.mean(train_accuracies):.2f}, Std: {np.std(train_accuracies):.2f} | Loss Mean: {np.mean(train_losses):.4f}, Std: {np.std(train_losses):.4f}")

# plot_loss_accuracy(train_losses_pit, train_accuracies_pit)
# plot_roc_curve(y_true_pit, y_probs_pit)

#Loading DEiT Model
model_deit = timm.create_model('deit_tiny_patch16_224', pretrained=True)

num_classes = len(train_dataset.dataset["converted_class"].unique())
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
    _, test_accuracy_deit, _, _, _ = evaluate_model(model_deit, test_loader, criterion)
    deit_train_epoch_accs.append(train_accuracies)
    deit_train_epoch_losses.append(train_losses)
    deit_test_accuracies.append(test_accuracy_deit)
    print(f"  DEiT Trial-{i+1} | Train Acc Mean: {np.mean(train_accuracies):.2f}, Std: {np.std(train_accuracies):.2f} | Loss Mean: {np.mean(train_losses):.4f}, Std: {np.std(train_losses):.4f}")

# plot_loss_accuracy(train_losses_deit, train_accuracies_deit)
# plot_roc_curve(y_true_deit, y_probs_deit)

# === COMPUTE MEAN AND STD FOR TRAIN/TEST ACCURACY AND TRAIN LOSS ===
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
plt.savefig('train_test_loss_accuracy_mean_sd_per_trial.png')
plt.show()
