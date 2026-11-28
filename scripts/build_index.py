"""Encode le catalogue et sauvegarde l'index vectoriel avec ses étiquettes."""

import json
import random
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

CATALOGUE = Path("data/catalogue")
METADONNEES = Path("data/polyvore-annotations/polyvore_item_metadata.json")
SORTIE = Path("index")
N_IMAGES = 30000
LOT = 32
MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"

SORTIE.mkdir(exist_ok=True)

print("Lecture des métadonnées (105 Mo, patiente)...")
meta = json.loads(METADONNEES.read_text(encoding="utf-8"))

chemins = sorted(CATALOGUE.glob("*.jpg"))
print(f"{len(chemins)} images dans le catalogue.")
random.seed(0)
chemins = random.sample(chemins, min(N_IMAGES, len(chemins)))

print("Chargement du modèle...")
model, _, preprocess = open_clip.create_model_and_transforms(MODELE)
model.eval()

vecteurs, etiquettes = [], []

for debut in range(0, len(chemins), LOT):
    images, ok = [], []
    for p in chemins[debut:debut + LOT]:
        try:
            images.append(preprocess(Image.open(p).convert("RGB")))
            ok.append(p)
        except Exception as erreur:
            print(f"  ignorée : {p.name} ({erreur})")
    if not images:
        continue
    with torch.no_grad():
        lot = model.encode_image(torch.stack(images), normalize=True)
    vecteurs.append(lot.numpy())
    for p in ok:
        m = meta.get(p.stem, {})
        etiquettes.append({
            "chemin": str(p),
            "id": p.stem,
            "categorie": m.get("semantic_category", "?"),
            "titre": (m.get("title") or m.get("url_name") or "")[:60],
        })
    print(f"  {len(etiquettes)}/{len(chemins)} encodées", end="\r")

matrice = np.concatenate(vecteurs).astype("float32")
np.save(SORTIE / "vecteurs.npy", matrice)
(SORTIE / "etiquettes.json").write_text(json.dumps(etiquettes), encoding="utf-8")

print(f"\nIndex : {matrice.shape[0]} images × {matrice.shape[1]} dimensions.")