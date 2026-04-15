import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torchvision.models import EfficientNet_B1_Weights
from torch.utils.data import DataLoader, Subset
import json
import random

# =========================
# CONFIG
# =========================
DATA_DIR = "data_full"
BATCH_SIZE = 32
EPOCHS_PHASE1 = 5
EPOCHS_PHASE2 = 5
LR_PHASE1 = 5e-4
LR_PHASE2 = 1e-5
VAL_SPLIT = 0.2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# TRANSFORMS
# =========================
weights = EfficientNet_B1_Weights.DEFAULT
mean = weights.transforms().mean
std = weights.transforms().std

train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
])

# =========================
# DATASET (SIN DATA LEAKAGE)
# =========================
full_dataset = datasets.ImageFolder(DATA_DIR)

with open("classes.json", "w") as f:
    json.dump(full_dataset.classes, f)

print("Clases:", full_dataset.classes)

indices = list(range(len(full_dataset)))
random.shuffle(indices)

split = int(len(indices) * (1 - VAL_SPLIT))
train_idx = indices[:split]
val_idx = indices[split:]

train_dataset = Subset(
    datasets.ImageFolder(DATA_DIR, transform=train_transforms),
    train_idx
)

val_dataset = Subset(
    datasets.ImageFolder(DATA_DIR, transform=val_transforms),
    val_idx
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

train_size = len(train_dataset)
val_size = len(val_dataset)

# =========================
# MODEL
# =========================
model = models.efficientnet_b1(weights=weights)

in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, len(full_dataset.classes))

model = model.to(DEVICE)

# =========================
# FUNC TRAIN
# =========================
def train_model(model, optimizer, epochs, phase_name):
    global best_acc

    for epoch in range(epochs):
        print(f"\n[{phase_name}] Epoch {epoch+1}/{epochs}")
        print("-" * 25)

        # TRAIN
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

        train_loss = running_loss / train_size
        train_acc = correct.double() / train_size

        print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")

        # VALIDATION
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

        val_loss = running_loss / val_size
        val_acc = correct.double() / val_size

        print(f"Val Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            print("🔥 Modelo guardado!")

# =========================
# LOSS
# =========================
criterion = nn.CrossEntropyLoss()
best_acc = 0.0

# =========================
# 🔥 FASE 1 (FREEZE BACKBONE)
# =========================
for param in model.features.parameters():
    param.requires_grad = False

optimizer = optim.Adam(model.parameters(), lr=LR_PHASE1)

print("\n🔥 FASE 1: Entrenando classifier...")
train_model(model, optimizer, EPOCHS_PHASE1, "FASE 1")

# =========================
# 🔥 FASE 2 (FINE-TUNING)
# =========================
print("\n🔥 FASE 2: Fine-tuning...")

# desbloquear últimas capas
for param in model.features.parameters():
    param.requires_grad = False

for param in model.features[-2:].parameters():
    param.requires_grad = True

optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_PHASE2)

train_model(model, optimizer, EPOCHS_PHASE2, "FASE 2")

print(f"\n🏁 Best Val Acc: {best_acc:.4f}")