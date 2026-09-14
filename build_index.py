"""Encode un échantillon du catalogue et sauvegarde l'index vectoriel."""

import json
import random
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

CATALOGUE = Path("data/polyvore/Re-PolyVore")
SORTIE = Path("index")
N_IMAGES = 1000
LOT = 32
MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"

SORTIE.mkdir(exist_ok=True)

chemins = sorted(CATALOGUE.rglob("*.jpg"))
print(f"{len(chemins)} images dans le catalogue.")
random.seed(0)
chemins = random.sample(chemins, min(N_IMAGES, len(chemins)))

print("Chargement du modèle...")
model, _, preprocess = open_clip.create_model_and_transforms(MODELE)
model.eval()

vecteurs, retenus = [], []

for debut in range(0, len(chemins), LOT):
    images, ok = [], []
    for p in chemins[debut:debut + LOT]:
        try:
            images.append(preprocess(Image.open(p).convert("RGB")))
            ok.append(str(p))
        except Exception as erreur:
            print(f"  ignorée : {p.name} ({erreur})")
    if not images:
        continue
    with torch.no_grad():
        lot = model.encode_image(torch.stack(images), normalize=True)
    vecteurs.append(lot.numpy())
    retenus.extend(ok)
    print(f"  {len(retenus)}/{len(chemins)} encodées", end="\r")

matrice = np.concatenate(vecteurs).astype("float32")
np.save(SORTIE / "vecteurs.npy", matrice)
(SORTIE / "chemins.json").write_text(json.dumps(retenus), encoding="utf-8")

print(f"\nIndex construit : {matrice.shape[0]} images × {matrice.shape[1]} dimensions.")