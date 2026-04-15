import torch
import torch.nn as nn
from torchvision import transforms, models
from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights
from PIL import Image
import os
import json

# =========================
# CONFIG
# =========================
MODELS_DIR = "models"
TEST_DIR = "test_data"
CLASSES_PATH = "classes.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# CARGAR CLASES
# =========================
with open(CLASSES_PATH, "r") as f:
    CLASS_NAMES = json.load(f)

# =========================
# TRANSFORMS
# =========================
weights = EfficientNet_B1_Weights.DEFAULT

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=weights.transforms().mean,
        std=weights.transforms().std
    ),
])

# =========================
# CARGAR MODELO SEGÚN NOMBRE
# =========================
def load_model(path):
    name = os.path.basename(path).lower()

    if "mobilenet" in name:
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, len(CLASS_NAMES))

    elif "resnet" in name:
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, len(CLASS_NAMES))

    else:
        model = efficientnet_b1(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, len(CLASS_NAMES))

    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()

    # 🔥 FP16 para acelerar (solo GPU)
    if DEVICE.type == "cuda":
        model.half()

    return model

# =========================
# CARGAR MODELOS
# =========================
models_dict = {}

print("🔄 Cargando modelos...")
for file in os.listdir(MODELS_DIR):
    if file.endswith(".pth"):
        path = os.path.join(MODELS_DIR, file)
        print(f"   → {file}")
        models_dict[file] = load_model(path)

# =========================
# EVALUACIÓN
# =========================
results = {name: 0 for name in models_dict}
total = 0

print("\n🚀 Evaluando...")

for root, _, files in os.walk(TEST_DIR):
    for img_name in files:

        img_path = os.path.join(root, img_name)
        true_label = os.path.basename(root)

        try:
            img = Image.open(img_path).convert("RGB")
        except:
            continue

        img = transform(img).unsqueeze(0).to(DEVICE)

        # FP16 si GPU
        if DEVICE.type == "cuda":
            img = img.half()

        total += 1

        with torch.no_grad():
            for model_name, model in models_dict.items():

                outputs = model(img)
                pred = torch.argmax(outputs, 1)
                pred_label = CLASS_NAMES[pred.item()]

                if pred_label == true_label:
                    results[model_name] += 1

# =========================
# RESULTADOS
# =========================
print("\n🏆 RESULTADOS FINALES:\n")

for model_name, correct in results.items():
    acc = correct / total * 100
    print(f"{model_name} → {acc:.2f}%")

print(f"\n📊 Total imágenes evaluadas: {total}")