import torch
import torch.nn as nn
from torchvision import transforms, models
from torchvision.models import efficientnet_b1
from PIL import Image
import os
import json
import csv

# =========================
# CONFIG
# =========================
MODELS_DIR = "models"
TEST_DIR = "test_data_extreme"
CLASSES_PATH = "classes.json"
OUTPUT_CSV = "predicciones.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Usando:", DEVICE)

# =========================
# CLASES
# =========================
with open(CLASSES_PATH, "r") as f:
    CLASS_NAMES = json.load(f)

NUM_CLASSES = len(CLASS_NAMES)

# =========================
# TRANSFORM
# =========================
base_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# =========================
# NORMALIZACIÓN
# =========================
mean = torch.tensor([0.485, 0.456, 0.406]).to(DEVICE)
std = torch.tensor([0.229, 0.224, 0.225]).to(DEVICE)

def normalize(tensor):
    return (tensor - mean[:, None, None]) / std[:, None, None]

# =========================
# LOAD MODEL
# =========================
def load_model(path):
    model = efficientnet_b1(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)

    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()

    if DEVICE.type == "cuda":
        model.half()

    return model

# =========================
# CARGAR MODELOS
# =========================
model_names = [f for f in os.listdir(MODELS_DIR) if f.endswith(".pth") and "resnet" not in f]

models_dict = {}

print("\n🔄 Cargando modelos...")
for name in model_names:
    path = os.path.join(MODELS_DIR, name)
    print(f"   → {name}")
    models_dict[name] = load_model(path)

# =========================
# TTA
# =========================
def get_tta_images(img):

    tta = []

    # original
    tta.append(img)

    # flip horizontal
    tta.append(torch.flip(img, dims=[2]))

    # zoom centro
    crop = transforms.CenterCrop(200)(img)
    crop = transforms.Resize((224,224))(crop)
    tta.append(crop)

    # zoom out
    resize_big = transforms.Resize((256,256))(img)
    resize_big = transforms.CenterCrop(224)(resize_big)
    tta.append(resize_big)

    return tta

# =========================
# PREDICCIÓN
# =========================
def predict_image(image_path):

    img = Image.open(image_path).convert("RGB")
    img = base_transform(img).to(DEVICE)

    # 🔥 FIX FP16
    if DEVICE.type == "cuda":
        img = img.half()

    tta_images = get_tta_images(img)

    probs_sum = torch.zeros(NUM_CLASSES).to(DEVICE)

    with torch.no_grad():
        for tta_img in tta_images:

            tta_img = normalize(tta_img)

            # 🔥 FIX FP16
            if DEVICE.type == "cuda":
                tta_img = tta_img.half()

            tta_img = tta_img.unsqueeze(0)

            for model in models_dict.values():
                outputs = model(tta_img)
                probs = torch.softmax(outputs, dim=1)
                probs_sum += probs.squeeze()

    pred_idx = torch.argmax(probs_sum).item()
    confidence = torch.max(probs_sum).item()

    return CLASS_NAMES[pred_idx], confidence

# =========================
# EVALUACIÓN + CSV
# =========================
correct = 0
total = 0

results = []

print("\n🚀 Evaluando...\n")

for root, dirs, files in os.walk(TEST_DIR):

    if root == TEST_DIR:
        continue

    true_label = os.path.basename(root)

    for img_name in files:

        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(root, img_name)

        print(f"📷 {img_name}")

        try:
            pred, conf = predict_image(img_path)
        except Exception as e:
            print("Error:", e)
            continue

        print(f"   → Predicción: {pred} ({conf:.2f})")
        print(f"   → Real: {true_label}\n")

        results.append([img_name, pred, conf])

        total += 1
        if pred == true_label:
            correct += 1

# =========================
# RESULTADOS
# =========================
if total == 0:
    print("❌ No se procesaron imágenes")
else:
    acc = correct / total * 100
    print(f"\n🎯 Accuracy: {acc:.2f}%")
    print(f"📊 Total: {total}")

# =========================
# GUARDAR CSV
# =========================
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["imagen", "prediccion", "confianza"])
    writer.writerows(results)

print(f"\n💾 CSV guardado en: {OUTPUT_CSV}")