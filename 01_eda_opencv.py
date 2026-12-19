import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import medmnist
from medmnist import INFO

os.makedirs("outputs", exist_ok=True)

data_flag = "bloodmnist"
info = INFO[data_flag]
DataClass = getattr(medmnist, info["python_class"])

train_dataset = DataClass(split="train", download=True, size=64)
val_dataset   = DataClass(split="val",   download=True, size=64)
test_dataset  = DataClass(split="test",  download=True, size=64)

X_train = train_dataset.imgs
y_train = train_dataset.labels.squeeze()

print("=== 1. データセット基本情報 ===")
print("訓練画像の shape:", X_train.shape, "dtype:", X_train.dtype)
print("検証画像の枚数:", len(val_dataset), "テスト画像の枚数:", len(test_dataset))
print("クラス一覧:", info["label"])

X_train_scaled = X_train.astype(np.float32) / 255.0
rgb_mean = X_train_scaled.mean(axis=(0,1,2),dtype=np.float64)
rgb_std  = X_train_scaled.std(axis=(0,1,2),dtype=np.float64)
print(f"RGB Mean: {rgb_mean.round(4)}")
print(f"RGB Std : {rgb_std.round(4)}")

classes, counts = np.unique(y_train, return_counts=True)
print("\n=== 2. クラス別データ数（訓練データ） ===")
for c, cnt in zip(classes, counts):
    print(f"Class {c} ({info['label'][str(c)][:20]:20s}): {cnt:4d} 枚")

plt.figure(figsize=(8, 4))
plt.bar([f"C{c}" for c in classes], counts, color="steelblue")
plt.title("BloodMNIST Class Distribution (Train)")
plt.xlabel("Class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/01_class_distribution.png")
plt.close()

fig, axes = plt.subplots(2, 4, figsize=(10, 5))
for c, ax in enumerate(axes.flatten()):
    sample_img = X_train[y_train == c][0]
    ax.imshow(sample_img)
    ax.set_title(f"C{c}: {info['label'][str(c)][:12]}")
    ax.axis("off")
plt.tight_layout()
plt.savefig("outputs/02_sample_per_class.png")
plt.close()

img_rgb = X_train[0] 

img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
img_rgb_restored = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

gray = cv2.cvtColor(img_rgb_restored, cv2.COLOR_RGB2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
_, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
edges = cv2.Canny(blur, 50, 150)

titles = ["Original (RGB)", "Wrong (BGR as RGB)", "Grayscale", "Gaussian Blur", "Otsu Threshold", "Canny Edges"]
images = [img_rgb_restored, img_bgr, gray, blur, thresh, edges]

fig, axes = plt.subplots(1, 6, figsize=(15, 3))
for ax, title, im in zip(axes, titles, images):
    if im.ndim == 2:
        ax.imshow(im, cmap="gray")
    else:
        ax.imshow(im)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig("outputs/03_opencv_pipeline.png")
plt.close()