import os
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights
from icrawler.builtin import BingImageCrawler
from PIL import Image
import json

# =========================
# CONFIG
# =========================
CLASSES = [
    "bicicleta", "gafas", "guitarra", "mochila", "paraguas",
    "reloj", "silla", "taza", "teclado", "zapato"
]

NUM_IMAGES_PER_CLASS = 100  # → total ~1000
TEST_DIR = "test_data"
MODELS_DIR = "models"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# DESCARGA DATASET
# =========================
def download_data():
    for cls in CLASSES:
        path = os.path.join(TEST_DIR, cls)
        os.makedirs(path, exist_ok=True)

        print(f"Descargando {cls}...")

        crawler = BingImageCrawler(storage={'root_dir': path})
        crawler.crawl(keyword=f"{cls} objeto real foto", max_num=NUM_IMAGES_PER_CLASS)

# =========================
# TRANSFORMS
# =========================
weights = EfficientNet_B1_Weights.DEFAULT
mean = weights.transforms().mean
std = weights.transforms().std

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
])

# =========================
# LOAD MODEL
# =========================
def load_model(path):
    model = efficientnet_b1(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

# =========================
# PREDICT
# =========================
def predict(model, image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        _, pred = torch.max(outputs, 1)

    return pred.item()

# =========================
# EVALUAR MODELO
# =========================
def evaluate_model(model):
    correct = 0
    total = 0

    for label_idx, cls in enumerate(CLASSES):
        folder = os.path.join(TEST_DIR, cls)

        for img_name in os.listdir(folder):
            img_path = os.path.join(folder, img_name)

            try:
                pred = predict(model, img_path)
                if pred == label_idx:
                    correct += 1
                total += 1
            except:
                continue

    acc = correct / total if total > 0 else 0
    return acc

# =========================
# MAIN
# =========================
if __name__ == "__main__":

    # 1. Descargar dataset
    if not os.path.exists(TEST_DIR):
        download_data()

    # 2. Cargar modelos
    models = {}
    for file in os.listdir(MODELS_DIR):
        if file.endswith(".pth"):
            path = os.path.join(MODELS_DIR, file)
            print(f"\nCargando {file}...")
            models[file] = load_model(path)

    # 3. Evaluar
    results = {}

    for name, model in models.items():
        print(f"\nEvaluando {name}...")
        acc = evaluate_model(model)
        results[name] = acc
        print(f"Accuracy: {acc*100:.2f}%")

    # 4. Ranking final
    print("\n🏆 RESULTADOS FINALES:")
    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)

    for name, acc in sorted_results:
        print(f"{name} → {acc*100:.2f}%")

    print(f"\n🥇 Mejor modelo: {sorted_results[0][0]}")