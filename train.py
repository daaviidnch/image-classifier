import os
import json
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from torchvision.models import EfficientNet_B1_Weights

# =========================
# CONFIG
# =========================
DATA_DIR = "data_augmented"
CLASSES_PATH = "classes.json"
BEST_MODEL_PATH = "best_model.pth"

BATCH_SIZE = 64
EPOCHS_PHASE1 = 5
EPOCHS_PHASE2 = 5
LR_PHASE1 = 5e-4
LR_PHASE2 = 1e-5
VAL_SPLIT = 0.2
PATIENCE = 3

NUM_WORKERS = 4
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# SEED
# =========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# NOISE
# =========================
class AddGaussianNoise:
    def __init__(self, std=0.04, p=0.5):
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if torch.rand(1).item() > self.p:
            return tensor
        noise = torch.randn_like(tensor) * self.std
        return torch.clamp(tensor + noise, 0.0, 1.0)


# =========================
# TRANSFORMS
# =========================
weights = EfficientNet_B1_Weights.DEFAULT
mean = weights.transforms().mean
std = weights.transforms().std

train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),  # 🔥 clave
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.25),
    transforms.ColorJitter(0.2, 0.2, 0.15, 0.03),

    transforms.RandomApply([
        transforms.GaussianBlur(5)
    ], p=0.3),  # 🔥 blur real

    transforms.ToTensor(),
    AddGaussianNoise(std=0.04, p=0.5),
    transforms.Normalize(mean, std),

    transforms.RandomErasing(p=0.25)
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])


# =========================
# MODEL
# =========================
def build_model(num_classes):
    model = models.efficientnet_b1(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model.to(DEVICE)


# =========================
# TRAIN LOOP
# =========================
def train_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda"):
            out = model(x)
            loss = criterion(out, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        out = model(x)
        loss = criterion(out, y)

        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)

    return total_loss / total, correct / total


# =========================
# MAIN
# =========================
def main():
    set_seed(SEED)
    print("Usando:", DEVICE)

    base_dataset = datasets.ImageFolder(DATA_DIR)
    classes = base_dataset.classes

    with open(CLASSES_PATH, "w") as f:
        json.dump(classes, f)

    indices = list(range(len(base_dataset)))
    random.shuffle(indices)

    split = int(len(indices) * (1 - VAL_SPLIT))
    train_idx, val_idx = indices[:split], indices[split:]

    train_dataset = Subset(
        datasets.ImageFolder(DATA_DIR, transform=train_transforms),
        train_idx
    )

    val_dataset = Subset(
        datasets.ImageFolder(DATA_DIR, transform=val_transforms),
        val_idx
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    model = build_model(len(classes))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    scaler = torch.amp.GradScaler("cuda")

    best_acc = 0

    # =========================
    # FASE 1 (freeze parcial)
    # =========================
    for param in model.features[:-2].parameters():
        param.requires_grad = False

    optimizer = optim.AdamW(model.parameters(), lr=LR_PHASE1, weight_decay=5e-4)

    print("\n🔥 FASE 1")

    for epoch in range(EPOCHS_PHASE1):
        tl, ta = train_epoch(model, train_loader, optimizer, criterion, scaler)
        vl, va = eval_epoch(model, val_loader, criterion)

        print(f"Epoch {epoch+1}: Train {ta:.4f} | Val {va:.4f}")

        if va > best_acc:
            best_acc = va
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print("🔥 guardado")

    # =========================
    # FASE 2 (full finetune)
    # =========================
    for param in model.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(model.parameters(), lr=LR_PHASE2, weight_decay=5e-4)

    print("\n🔥 FASE 2")

    for epoch in range(EPOCHS_PHASE2):
        tl, ta = train_epoch(model, train_loader, optimizer, criterion, scaler)
        vl, va = eval_epoch(model, val_loader, criterion)

        print(f"Epoch {epoch+1}: Train {ta:.4f} | Val {va:.4f}")

        if va > best_acc:
            best_acc = va
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print("🔥 guardado")

    print("\n🏁 BEST:", best_acc)


if __name__ == "__main__":
    main()