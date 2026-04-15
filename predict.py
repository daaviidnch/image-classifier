import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights
from PIL import Image
import json
import os

# =========================
# CONFIG
# =========================
MODEL_PATH = "best_model.pth"
CLASSES_PATH = "classes.json"
TEST_DIR = "test"
NUM_CLASSES = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# CARGAR CLASES
# =========================
with open(CLASSES_PATH, "r") as f:
    CLASS_NAMES = json.load(f)

print("Clases:", CLASS_NAMES)

# =========================
# TRANSFORMS
# =========================
weights = EfficientNet_B1_Weights.DEFAULT
mean = weights.transforms().mean
std = weights.transforms().std

transform = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
])

# =========================
# LOAD MODEL
# =========================
model = efficientnet_b1(weights=None)

in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# =========================
# PREDICT
# =========================
def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)

    return probs.squeeze().cpu().numpy()

# =========================
# BATCH
# =========================
def run_batch():
    print("\n🔍 Predicciones en test:\n")

    for file in os.listdir(TEST_DIR):
        if not file.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        path = os.path.join(TEST_DIR, file)
        probs = predict(path)

        # Top 1
        top1_idx = probs.argmax()
        top1_class = CLASS_NAMES[top1_idx]
        top1_conf = probs[top1_idx]

        # Top 3
        top3 = sorted(
            list(enumerate(probs)),
            key=lambda x: x[1],
            reverse=True
        )[:3]

        print(f"{file}")
        print(f"  → Predicción: {top1_class}")
        print(f"  → Confianza: {top1_conf*100:.2f}%")

        print("  → Top 3:")
        for idx, prob in top3:
            print(f"     {CLASS_NAMES[idx]} → {prob*100:.2f}%")

        print("-" * 30)

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    run_batch()