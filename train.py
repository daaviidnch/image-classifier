import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os
import json

# =========================
# CONFIG
# =========================
DATA_DIR = "data"
BATCH_SIZE = 32
EPOCHS_FREEZE = 5
EPOCHS_FINETUNE = 10
LR = 0.0003
NUM_CLASSES = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# TRANSFORMS
# =========================
train_transforms = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transforms = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# DATASETS
# =========================
train_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_transforms)
val_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=val_transforms)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Clases: {train_dataset.classes}")

# 🔥 Guardar clases
with open("classes.json", "w") as f:
    json.dump(train_dataset.classes, f)

# =========================
# MODEL
# =========================
model = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT)

# Cambiar clasificador
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

model = model.to(DEVICE)

# =========================
# LOSS
# =========================
criterion = nn.CrossEntropyLoss()

# =========================
# TRAIN FUNCTION
# =========================
def train_model(epochs, optimizer, scheduler=None):
    best_acc = 0.0

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 20)

        # ===== TRAIN =====
        model.train()
        running_loss = 0.0
        correct = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data)

        train_loss = running_loss / len(train_dataset)
        train_acc = correct.double() / len(train_dataset)

        print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")

        # ===== VALIDATION =====
        model.eval()
        running_loss = 0.0
        correct = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                running_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                correct += torch.sum(preds == labels.data)

        val_loss = running_loss / len(val_dataset)
        val_acc = correct.double() / len(val_dataset)

        print(f"Val Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")

        # guardar mejor modelo
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            print("🔥 Modelo guardado!")

        if scheduler:
            scheduler.step(val_loss)

    print(f"\nBest Val Acc: {best_acc:.4f}")

# =========================
# MAIN
# =========================
if __name__ == "__main__":

    # =========================
    # FASE 1: FREEZE
    # =========================
    print("\n🔒 Fase 1: Entrenando SOLO el classifier")

    for param in model.features.parameters():
        param.requires_grad = False

    optimizer = optim.Adam(model.classifier.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)

    train_model(EPOCHS_FREEZE, optimizer, scheduler)

    # =========================
    # FASE 2: FINETUNE
    # =========================
    print("\n🔥 Fase 2: Fine-tuning completo")

    for param in model.parameters():
        param.requires_grad = True

    optimizer = optim.Adam(model.parameters(), lr=LR/10, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)

    train_model(EPOCHS_FINETUNE, optimizer, scheduler)