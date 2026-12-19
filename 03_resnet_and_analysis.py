import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, models
import medmnist
from medmnist import INFO
from sklearn.metrics import f1_score, confusion_matrix, classification_report

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

os.makedirs("outputs", exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MEAN = [0.7961, 0.6596, 0.6963]
STD  = [0.2233, 0.2546, 0.0947]

CLASS_NAMES = [
    "0:basophil", "1:eosinophil", "2:erythroblast", "3:immature_gran",
    "4:lymphocyte", "5:monocyte", "6:neutrophil", "7:platelet"
]

def get_dataloaders(batch_size=128):
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    DataClass = getattr(medmnist, INFO["bloodmnist"]["python_class"])
    train_ds = DataClass(split="train", transform=train_tf, download=True, size=64)
    val_ds   = DataClass(split="val",   transform=eval_tf,  download=True, size=64)
    test_ds  = DataClass(split="test",  transform=eval_tf,  download=True, size=64)

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2),
        DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2),
        test_ds,
    )

def build_resnet18(num_classes=8):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model

@torch.no_grad()
def predict_all(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []
    for images, labels in loader:
        images = images.to(device)
        labels = labels.squeeze(1).long().to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)

        probs = torch.softmax(outputs, dim=1)
        preds = outputs.argmax(dim=1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_probs  = np.concatenate(all_probs)
    all_preds  = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    avg_loss = total_loss / len(loader.dataset)
    acc = np.mean(all_preds == all_labels)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return avg_loss, acc, macro_f1, all_preds, all_labels, all_probs

def main():
    set_seed(42)
    train_loader, val_loader, test_loader, raw_test_ds = get_dataloaders()

    model = build_resnet18(num_classes=8).to(device)
    criterion = nn.CrossEntropyLoss()
    epochs = 15
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1 = 0.0
    best_path = "outputs/exp3_resnet18_best.pt"
    val_f1_hist = []

    print("========== exp3_resnet18_transfer (Augmentation=True + CosineLR) ==========")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.squeeze(1).long().to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)
        val_loss, val_acc, val_f1, _, _, _ = predict_all(model, val_loader, criterion)
        val_f1_hist.append(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_path)

        if epoch % 3 == 0 or epoch == 1:
            cur_lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch:2d}/{epochs} (lr={cur_lr:.5f}) | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}")

    model.load_state_dict(torch.load(best_path, weights_only=True))
    _, test_acc, test_f1, preds, labels, probs = predict_all(model, test_loader, criterion)
    print(f"\n--> [exp3_resnet18] Best Val Macro-F1: {best_val_f1:.4f} | Final Test Acc: {test_acc:.4f} | Final Test Macro-F1: {test_f1:.4f}")

    print("\n=== クラス別分類性能レポート (Test Set) ===")
    print(classification_report(labels, preds, target_names=CLASS_NAMES, digits=4))

    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(CLASS_NAMES, fontsize=9)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix - ResNet18 (Test Acc: {test_acc:.4f}, Macro-F1: {test_f1:.4f})")

    thresh = cm.max() / 2.0
    for i in range(8):
        for j in range(8):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    plt.tight_layout()
    plt.savefig("outputs/05_confusion_matrix.png")
    plt.close()

    wrong_indices = np.where(preds!=labels)[0]
    print(f"テストデータ {len(labels)} 枚中、誤分類は {len(wrong_indices)} 枚でした。")

    num_show = min(8, len(wrong_indices))
    if num_show > 0:
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        for k, ax in enumerate(axes.flatten()):
            if k < num_show:
                idx = wrong_indices[k]
                raw_img = raw_test_ds.imgs[idx] 
                t_cls = labels[idx]
                p_cls = preds[idx]
                conf  = probs[idx, p_cls]
                ax.imshow(raw_img)
                ax.set_title(f"True: {CLASS_NAMES[t_cls]}\nPred: {CLASS_NAMES[p_cls]} ({conf:.2f})", fontsize=8.5, color="darkred")
            ax.axis("off")
        plt.suptitle("Misclassified Blood Cell Samples (ResNet18)", fontsize=12)
        plt.tight_layout()
        plt.savefig("outputs/06_misclassified_samples.png")
        plt.close()

if __name__ == "__main__":
    main()