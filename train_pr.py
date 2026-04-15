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
DATA_DIR = "data_full"
CLASSES_PATH = "classes.json"
BEST_MODEL_PATH = "best_model.pth"

BATCH_SIZE = 64
EPOCHS_PHASE1 = 5
EPOCHS_PHASE2 = 5
LR_PHASE1 = 5e-4
LR_PHASE2 = 1e-5
VAL_SPLIT = 0.2
PATIENCE = 3

NUM_WORKERS = 4  # si Windows te da guerra, baja esto a 0

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# REPRODUCIBILIDAD
# =========================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# TRANSFORM DE RUIDO
# =========================
class AddGaussianNoise:
    def __init__(self, mean=0.0, std=0.03, p=0.5):
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if torch.rand(1).item() > self.p:
            return tensor
        noise = torch.randn_like(tensor) * self.std + self.mean
        return torch.clamp(tensor + noise, 0.0, 1.0)

    def __repr__(self):
        return f"{self.__class__.__name__}(mean={self.mean}, std={self.std}, p={self.p})"
# =========================
# TRANSFORMS
# =========================
weights = EfficientNet_B1_Weights.DEFAULT
mean = weights.transforms().mean
std = weights.transforms().std

train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(20),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.25),
    transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15, hue=0.03),
    transforms.ToTensor(),
    AddGaussianNoise(mean=0.0, std=0.04, p=0.5),
    transforms.Normalize(mean=mean, std=std),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0),
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize  (mean=mean, std=std),
])


# =========================
# MODELO
# =========================
def build_model(num_classes: int):
    model = models.efficientnet_b1(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model.to(DEVICE)


# =========================
# TRAIN / EVAL
# =========================
def train_one_epoch(model, loader, criterion, optimizer, use_amp):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast(device_type="cuda"):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, use_amp):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        if use_amp:
            with torch.amp.autocast(device_type="cuda"):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * inputs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def run_phase(
    model,
    train_loader,
    val_loader,
    epochs,
    optimizer,
    scheduler,
    criterion,
    phase_name,
    best_acc_so_far,
):
    use_amp = DEVICE.type == "cuda"
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        print(f"\n[{phase_name}] Epoch {epoch}/{epochs}")
        print("-" * 25)

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, use_amp)
        val_loss, val_acc = evaluate(model, val_loader, criterion, use_amp)

        if scheduler is not None:
            scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
        print(f"Val Loss:   {val_loss:.4f} | Acc: {val_acc:.4f}")

        if val_acc > best_acc_so_far:
            best_acc_so_far = val_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print("🔥 Modelo guardado!")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= PATIENCE:
            print("⛔ Early stopping")
            break

    return best_acc_so_far


# =========================
# MAIN
# =========================
def main():
    set_seed(SEED)
    print("Usando:", DEVICE)
    torch.backends.cudnn.benchmark = True

    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"No existe la carpeta '{DATA_DIR}'.")

    base_dataset = datasets.ImageFolder(DATA_DIR)
    class_names = base_dataset.classes

    with open(CLASSES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    print("Clases:", class_names)

    indices = list(range(len(base_dataset)))
    random.shuffle(indices)

    split_idx = int(len(indices) * (1 - VAL_SPLIT))
    train_idx = indices[:split_idx]
    val_idx = indices[split_idx:]

    train_dataset = Subset(
        datasets.ImageFolder(DATA_DIR, transform=train_transforms),
        train_idx
    )
    val_dataset = Subset(
        datasets.ImageFolder(DATA_DIR, transform=val_transforms),
        val_idx
    )

    pin_memory = DEVICE.type == "cuda"
    persistent_workers = NUM_WORKERS > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    model = build_model(len(class_names))

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_acc = 0.0

    # =========================
    # FASE 1: entrenar cabeza
    # =========================
    for param in model.features.parameters():
        param.requires_grad = False

    optimizer = optim.AdamW(model.classifier.parameters(), lr=LR_PHASE1, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)

    print("\n🔥 FASE 1: Entrenando classifier...")
    best_acc = run_phase(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS_PHASE1,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        phase_name="FASE 1",
        best_acc_so_far=best_acc,
    )

    # =========================
    # FASE 2: fine-tuning completo
    # =========================
    print("\n🔥 FASE 2: Fine-tuning completo...")

    for param in model.features.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(model.parameters(), lr=LR_PHASE2, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)

    best_acc = run_phase(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS_PHASE2,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        phase_name="FASE 2",
        best_acc_so_far=best_acc,
    )

    print(f"\n🏁 Best Val Acc: {best_acc:.4f}")
    print(f"💾 Guardado en: {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()