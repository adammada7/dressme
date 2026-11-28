"""Premier contact avec un modèle d'embedding mode.
Encode les images du dossier images/ et affiche leurs similarités."""

from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"

print("Chargement du modèle (long au premier lancement)...")
model, _, preprocess = open_clip.create_model_and_transforms(MODELE)
tokenizer = open_clip.get_tokenizer(MODELE)
model.eval()

# --- 1. Encoder les images ---------------------------------------------
chemins = sorted(Path("images").glob("*.jpg")) + sorted(Path("images").glob("*.png"))
if not chemins:
    raise SystemExit("Aucune image trouvée dans images/")

lot = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in chemins])

with torch.no_grad():
    vecteurs = model.encode_image(lot, normalize=True)

print(f"\n{len(chemins)} images encodées.")
print(f"Chaque image est devenue un vecteur de {vecteurs.shape[1]} nombres.")
print(f"\nLes 8 premières valeurs de {chemins[0].name} :")
print(vecteurs[0][:8].numpy())

# --- 2. Comparer les images entre elles --------------------------------
# Les vecteurs sont normalisés : le produit scalaire EST la similarité cosinus.
similarites = (vecteurs @ vecteurs.T).numpy()

print("\n--- Matrice de similarité (1.00 = identique) ---")
noms = [p.name for p in chemins]
print("            " + "".join(f"{n[:8]:>10}" for n in noms))
for i, n in enumerate(noms):
    ligne = "".join(f"{similarites[i][j]:>10.3f}" for j in range(len(noms)))
    print(f"{n[:10]:<12}{ligne}")

# --- 3. Chercher avec du texte -----------------------------------------
requetes = ["a white sneaker", "a black jacket", "a summer dress"]
with torch.no_grad():
    vect_texte = model.encode_text(tokenizer(requetes), normalize=True)

print("\n--- Recherche textuelle ---")
scores = (vect_texte @ vecteurs.T).numpy()
for i, requete in enumerate(requetes):
    meilleur = int(np.argmax(scores[i]))
    print(f'"{requete}" → {noms[meilleur]} (score {scores[i][meilleur]:.3f})')