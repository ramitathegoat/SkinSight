"""
SkinSight — Optional Training Script
=====================================
You do NOT need to run this to use the app.
The app already uses a pretrained model from Hugging Face (VRJBro/skin-cancer-detection).

Run this ONLY if you want to train your own custom model on your own dataset.

Prerequisites:
    - Place images in data/train/benign/, data/train/malignant/
    - Place images in data/test/benign/,  data/test/malignant/
    - conda activate skinsight-env
    - python train.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time

# ── Config ─────────────────────────────────────────────────────────────────────
DATA_DIR      = "data"
MODEL_SAVE    = "models/skinsight_model.pth"
BATCH_SIZE    = 32
NUM_EPOCHS    = 20
LEARNING_RATE = 1e-4
NUM_CLASSES   = 2
IMG_SIZE      = 224
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"🖥️  Device: {DEVICE}")
os.makedirs("models", exist_ok=True)

# ── Transforms ─────────────────────────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ── Dataset ────────────────────────────────────────────────────────────────────
train_ds = ImageFolder(os.path.join(DATA_DIR,"train"), transform=train_tf)
test_ds  = ImageFolder(os.path.join(DATA_DIR,"test"),  transform=val_tf)
train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
print(f"📂 Train: {len(train_ds)} | Test: {len(test_ds)} | Classes: {train_ds.classes}")

# ── Model ──────────────────────────────────────────────────────────────────────
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
for p in model.parameters(): p.requires_grad = False
model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

# ── Training loop ──────────────────────────────────────────────────────────────
best_acc = 0.0
history  = {"train_loss":[],"train_acc":[],"val_loss":[],"val_acc":[]}

for epoch in range(NUM_EPOCHS):
    t0 = time.time()
    model.train()
    tl, tc = 0.0, 0
    for x, y in train_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward(); optimizer.step()
        tl += loss.item()*x.size(0); tc += (out.argmax(1)==y).sum().item()

    model.eval(); vl, vc = 0.0, 0
    with torch.no_grad():
        for x, y in test_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x); loss = criterion(out, y)
            vl += loss.item()*x.size(0); vc += (out.argmax(1)==y).sum().item()

    scheduler.step()
    ta = tc/len(train_ds); va = vc/len(test_ds)
    history["train_loss"].append(tl/len(train_ds)); history["train_acc"].append(ta)
    history["val_loss"].append(vl/len(test_ds));    history["val_acc"].append(va)
    print(f"[{epoch+1:02d}/{NUM_EPOCHS}] Train {ta:.4f} | Val {va:.4f} | {time.time()-t0:.1f}s")

    if va > best_acc:
        best_acc = va
        torch.save(model.state_dict(), MODEL_SAVE)
        print(f"  💾 Saved best model ({best_acc:.4f})")

print(f"\n✅ Done! Best val accuracy: {best_acc:.4f}")
print("📁 Model saved to", MODEL_SAVE)
print("🚀 Run  python app.py  to use your custom model")
