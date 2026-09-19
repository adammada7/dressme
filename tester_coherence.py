"""La similarité visuelle prédit-elle la cohérence d'une tenue ?"""

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

BASE = Path("data/polyvore-annotations")
MIN_PIECES = 3
MAX_TENUES = 3000
TEMOINS = 5

# Une tenue digne de ce nom contient au moins un vrai vêtement.
VETEMENTS = {"tops", "bottoms", "all-body", "outerwear"}

random.seed(0)

vecteurs = np.load("index/vecteurs.npy")
etiquettes = json.loads(Path("index/etiquettes.json").read_text(encoding="utf-8"))
rang = {e["id"]: i for i, e in enumerate(etiquettes)}
print(f"{len(rang)} pièces encodées disponibles.")

print("Lecture des métadonnées (105 Mo)...")
meta = json.loads((BASE / "polyvore_item_metadata.json").read_text(encoding="utf-8"))
tenues = json.loads((BASE / "nondisjoint" / "train.json").read_text(encoding="utf-8"))
print(f"{len(tenues)} tenues annotées.\n")


def categorie(item_id: str) -> str:
    return (meta.get(item_id) or {}).get("semantic_category") or "?"


reservoir = {}
for etiquette in etiquettes:
    reservoir.setdefault(categorie(etiquette["id"]), []).append(rang[etiquette["id"]])


def coherence(indices) -> float:
    """Similarité cosinus moyenne entre toutes les paires."""
    v = vecteurs[indices]
    similarites = v @ v.T
    n = len(indices)
    return (similarites.sum() - n) / (n * (n - 1))


groupes = {
    "toutes": {"victoires": 0, "total": 0, "ecarts": []},
    "vestimentaires": {"victoires": 0, "total": 0, "ecarts": []},
}
compositions = Counter()
retenues, sautees = 0, 0

for tenue in tenues:
    presentes = [(rang[i["item_id"]], categorie(i["item_id"]))
                 for i in tenue["items"] if i["item_id"] in rang]
    if len(presentes) < MIN_PIECES:
        sautees += 1
        continue

    indices = [i for i, _ in presentes]
    cats = [c for _, c in presentes]
    if any(len(reservoir.get(c, [])) < 10 for c in cats):
        sautees += 1
        continue

    score_reel = coherence(indices)
    temoins = [
        coherence([random.choice(reservoir[c]) for c in cats])
        for _ in range(TEMOINS)
    ]
    ecart = score_reel - sum(temoins) / len(temoins)

    cibles = ["toutes"]
    if VETEMENTS & set(cats):
        cibles.append("vestimentaires")
        compositions[tuple(sorted(cats))] += 1

    for nom in cibles:
        groupes[nom]["victoires"] += ecart > 0
        groupes[nom]["total"] += 1
        groupes[nom]["ecarts"].append(ecart)

    retenues += 1
    if retenues >= MAX_TENUES:
        break
    if retenues % 200 == 0:
        print(f"  {retenues} tenues analysées", end="\r")

print(f"\n\n{retenues} tenues exploitables ({sautees} écartées)\n")

for nom, g in groupes.items():
    if not g["total"]:
        continue
    ecarts = np.array(g["ecarts"])
    print(f"--- {nom} ({g['total']} tenues)")
    print(f"    bat le hasard dans {g['victoires'] / g['total']:.1%} des cas")
    print(f"    écart moyen {ecarts.mean():+.4f}, médian {np.median(ecarts):+.4f}\n")

print("Compositions vestimentaires les plus fréquentes :")
for composition, nombre in compositions.most_common(8):
    print(f"  {nombre:4d}  {' + '.join(composition)}")