"""Quelles règles de couleur les vraies tenues respectent-elles ?"""

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import open_clip

from attributs_requete import PROMPTS_COULEUR, vecteurs_classes

BASE = Path("data/polyvore-annotations")
MIN_PIECES = 3
MAX_TENUES = 3000
NEUTRES = {"noir", "blanc", "gris", "beige", "marron"}
VETEMENTS = {"tops", "bottoms", "all-body", "outerwear"}

random.seed(0)

print("Chargement du modèle...")
model, _, _ = open_clip.create_model_and_transforms("hf-hub:Marqo/marqo-fashionSigLIP")
tokenizer = open_clip.get_tokenizer("hf-hub:Marqo/marqo-fashionSigLIP")
model.eval()
noms_couleur, matrice_couleur = vecteurs_classes(model, tokenizer, PROMPTS_COULEUR)

vecteurs = np.load("index/vecteurs.npy")
etiquettes = json.loads(Path("index/etiquettes.json").read_text(encoding="utf-8"))
rang = {e["id"]: i for i, e in enumerate(etiquettes)}

print("Couleur de chaque pièce...")
indices_couleur = (vecteurs @ matrice_couleur.T).argmax(axis=1)
couleur_de = {e["id"]: noms_couleur[indices_couleur[i]]
              for i, e in enumerate(etiquettes)}

print("Lecture des métadonnées (105 Mo)...")
meta = json.loads((BASE / "polyvore_item_metadata.json").read_text(encoding="utf-8"))
tenues = json.loads((BASE / "nondisjoint" / "train.json").read_text(encoding="utf-8"))


def categorie(item_id):
    return (meta.get(item_id) or {}).get("semantic_category") or "?"


# Réservoir par catégorie, pour fabriquer des tenues témoins comparables.
reservoir = {}
for e in etiquettes:
    reservoir.setdefault(categorie(e["id"]), []).append(e["id"])


def profil(ids):
    """Statistiques de couleur d'une tenue."""
    couleurs = [couleur_de[i] for i in ids]
    n = len(couleurs)
    return {
        "distinctes": len(set(couleurs)),
        "part_neutres": sum(c in NEUTRES for c in couleurs) / n,
        "monochrome": len(set(couleurs)) == 1,
        "couleurs_vives": len([c for c in set(couleurs) if c not in NEUTRES]),
        "paires": {tuple(sorted((a, b)))
                   for i, a in enumerate(couleurs) for b in couleurs[i + 1:] if a != b},
    }


reels, temoins = [], []
paires_reelles, paires_temoins = Counter(), Counter()
retenues = 0

for tenue in tenues:
    ids = [i["item_id"] for i in tenue["items"] if i["item_id"] in rang]
    if len(ids) < MIN_PIECES:
        continue
    cats = [categorie(i) for i in ids]
    if not (VETEMENTS & set(cats)):
        continue
    if any(len(reservoir.get(c, [])) < 10 for c in cats):
        continue

    p = profil(ids)
    reels.append(p)
    paires_reelles.update(p["paires"])

    factice = [random.choice(reservoir[c]) for c in cats]
    t = profil(factice)
    temoins.append(t)
    paires_temoins.update(t["paires"])

    retenues += 1
    if retenues >= MAX_TENUES:
        break

print(f"\n{retenues} tenues analysées.\n")


def moyenne(liste, champ):
    return sum(x[champ] for x in liste) / len(liste)


print(f"{'':28} {'réelles':>9} {'hasard':>9}")
for champ, libelle in [
    ("distinctes", "couleurs distinctes"),
    ("part_neutres", "part de neutres"),
    ("monochrome", "tenues monochromes"),
    ("couleurs_vives", "couleurs vives distinctes"),
]:
    print(f"{libelle:28} {moyenne(reels, champ):9.2f} {moyenne(temoins, champ):9.2f}")

print("\nPaires de couleurs les plus sur-représentées dans les vraies tenues :")
lift = []
for paire, n_reel in paires_reelles.items():
    n_temoin = paires_temoins.get(paire, 0)
    if n_reel >= 20:
        lift.append((n_reel / max(n_temoin, 1), paire, n_reel, n_temoin))

for rapport, paire, n_reel, n_temoin in sorted(lift, reverse=True)[:8]:
    print(f"  ×{rapport:4.2f}  {paire[0]:<8} + {paire[1]:<8} "
          f"({n_reel} réelles / {n_temoin} au hasard)")

print("\nPaires les plus sous-représentées :")
for rapport, paire, n_reel, n_temoin in sorted(lift)[:8]:
    print(f"  ×{rapport:4.2f}  {paire[0]:<8} + {paire[1]:<8} "
          f"({n_reel} réelles / {n_temoin} au hasard)")