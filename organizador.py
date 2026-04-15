import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split
from collections import Counter

# ========================
# CONFIG
# ========================
CSV_FILE = "labels.csv"
IMG_DIR = "images"
OUTPUT_DIR = "data"
SPLIT = 0.25
SEED = 42

# ========================
# LEER CSV
# ========================
df = pd.read_csv(CSV_FILE)

# Nos quedamos solo con lo importante
df = df[['archivo', 'clase']]

print("📊 Clases originales:")
print(Counter(df['clase']))

# ========================
# SPLIT (CLAVE)
# ========================
train_df, val_df = train_test_split(
    df,
    test_size=SPLIT,
    stratify=df['clase'],
    random_state=SEED
)

print("\n📊 Distribución TRAIN:")
print(Counter(train_df['clase']))

print("\n📊 Distribución VAL:")
print(Counter(val_df['clase']))

# ========================
# CREAR ESTRUCTURA
# ========================
def create_folders(df, split):
    for label in df['clase'].unique():
        path = os.path.join(OUTPUT_DIR, split, label)
        os.makedirs(path, exist_ok=True)

create_folders(train_df, "train")
create_folders(val_df, "val")

# ========================
# COPIAR IMÁGENES
# ========================
def copy_images(df, split):
    missing = 0

    for _, row in df.iterrows():
        img_name = row['archivo']
        label = row['clase']

        src = os.path.join(IMG_DIR, img_name)
        dst = os.path.join(OUTPUT_DIR, split, label, img_name)

        if os.path.exists(src):
            shutil.copy(src, dst)
        else:
            print(f"⚠️ No encontrada: {img_name}")
            missing += 1

    return missing

print("\n📂 Copiando TRAIN...")
missing_train = copy_images(train_df, "train")

print("\n📂 Copiando VAL...")
missing_val = copy_images(val_df, "val")

# ========================
# CHECK FINAL
# ========================
print("\n✅ RESUMEN FINAL")

print(f"Imágenes train: {len(train_df)}")
print(f"Imágenes val: {len(val_df)}")

print(f"Faltantes train: {missing_train}")
print(f"Faltantes val: {missing_val}")

print("\n📁 Estructura creada en /data")

# ========================
# VERIFICACIÓN PYTORCH
# ========================
try:
    from torchvision import datasets

    train_dataset = datasets.ImageFolder(os.path.join(OUTPUT_DIR, "train"))
    val_dataset = datasets.ImageFolder(os.path.join(OUTPUT_DIR, "val"))

    print("\n🧠 Clases detectadas por PyTorch:")
    print(train_dataset.classes)

    print(f"\nTrain size: {len(train_dataset)}")
    print(f"Val size: {len(val_dataset)}")

except Exception as e:
    print("\n⚠️ Error verificando con PyTorch:", e)