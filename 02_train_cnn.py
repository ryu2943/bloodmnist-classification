import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import medmnist
from medmnist import INFO
from sklearn.metrics import f1_score

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

os.makedirs("outputs", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

MEAN = [0.7961, 0.6596, 0.6963]
STD  = [0.2233, 0.2546, 0.0947]

def get_dataloaders(use_augmentation=False, batch_size=128):
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])
    else:
        train_transform = eval_transform

    DataClass = getattr(medmnist, INFO["bloodmnist"]["python_class"])
    train_ds = DataClass(split="train", transform=train_transform, download=True, size=64)
    val_ds   = DataClass(split="val",   transform=eval_transform,  download=True, size=64)
    test_ds  = DataClass(split="test",  transform=eval_transform,  download=True, size=64)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader, test_loader

class SimpleBloodCNN(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),                 
            nn.Dropout(0.3),
            nn.Linear(128, num_classes), 
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

@torch.no_grad() 
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.squeeze(1).long().to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1) 
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_preds  = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    avg_loss = total_loss / len(loader.dataset)
    acc = np.mean(all_preds == all_labels)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return avg_loss, acc, macro_f1

def run_experiment(exp_name, use_augmentation, epochs=15, lr=1e-3):
    print(f"\n========== {exp_name} (Augmentation={use_augmentation}) ==========")
    set_seed(42)
    train_loader, val_loader, test_loader = get_dataloaders(use_augmentation)

    model = SimpleBloodCNN(num_classes=8).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_val_f1 = 0.0
    best_path = f"outputs/{exp_name}_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.squeeze(1).long().to(device)

            optimizer.zero_grad()
            outputs =model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_path)

        if epoch % 3 == 0 or epoch == 1:
            print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}")

    model.load_state_dict(torch.load(best_path, weights_only=True))
    _, test_acc, test_f1 = evaluate(model, test_loader, criterion)
    print(f"--> [{exp_name}] Best Val Macro-F1: {best_val_f1:.4f} | Final Test Acc: {test_acc:.4f} | Final Test Macro-F1: {test_f1:.4f}")
    return history, test_acc, test_f1

if __name__ == "__main__":
    hist_no_aug, acc1, f1_1 = run_experiment("exp1_cnn_no_aug", use_augmentation=False, epochs=15)
    hist_aug,    acc2, f1_2 = run_experiment("exp2_cnn_with_aug", use_augmentation=True,  epochs=15)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(hist_no_aug["train_loss"], "--", label="Exp1 Train (No Aug)", color="tab:blue")
    axes[0].plot(hist_no_aug["val_loss"],   "-",  label="Exp1 Val (No Aug)",   color="tab:blue")
    axes[0].plot(hist_aug["train_loss"],    "--", label="Exp2 Train (With Aug)", color="tab:orange")
    axes[0].plot(hist_aug["val_loss"],      "-",  label="Exp2 Val (With Aug)",   color="tab:orange")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hist_no_aug["val_f1"], "-o", markersize=4, label="Exp1 No Aug",   color="tab:blue")
    axes[1].plot(hist_aug["val_f1"],    "-o", markersize=4, label="Exp2 With Aug", color="tab:orange")
    axes[1].set_title("Validation Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("outputs/04_cnn_learning_curves.png")
    plt.close()