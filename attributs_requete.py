"""Prédiction des attributs d'une requête, et reclassement des résultats."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

# Les vecteurs de classes ne dépendent que des prompts et du modèle : les
# recalculer à chaque démarrage coûte près de trois minutes de CPU pour un
# résultat toujours identique. On les grave dans un fichier, calculé une fois
# à la construction de l'image Docker.
CACHE_ATTRIBUTS = Path(os.environ.get("CACHE_ATTRIBUTS", "cache_attributs.npz"))
GROUPES = ("couleur", "longueur", "famille")

PROMPTS_COULEUR = {
    couleur: [f"a {mot} piece of clothing", f"a {mot} garment on a white background"]
    for couleur, mot in {
        "noir": "black", "blanc": "white", "gris": "grey", "bleu": "blue",
        "marron": "brown", "rouge": "red", "vert": "green", "beige": "beige",
    }.items()
}

PROMPTS_LONGUEUR = {
    "court": ["short shorts, well above the knee",
              "a very short garment showing the legs", "a mini skirt"],
    "mi_long": ["a knee-length garment",
                "cropped trousers ending at the calf",
                "a midi skirt reaching mid-calf"],
    "long": ["full-length trousers reaching the ankles",
             "a long garment down to the floor", "a maxi dress"],
}

PROMPTS_FAMILLE = {
    "hauts": ["a t-shirt", "a shirt or blouse", "a sweater"],
    "bas": ["a pair of trousers", "a pair of shorts", "a skirt"],
    "robes": ["a dress", "a jumpsuit"],
    "vestes": ["a jacket", "a coat"],
    "chaussures": ["a pair of shoes", "sneakers", "boots"],
    "accessoires": ["a handbag", "a belt", "a hat or sunglasses"],
}

# Bonus ajoutés au score de similarité quand l'attribut correspond.
BONUS_COULEUR = 0.020
BONUS_LONGUEUR = 0.030
# Écart minimal entre la meilleure et la deuxième classe pour oser décider.
MARGE = 0.010


def vecteurs_classes(model, tokenizer, prompts: dict):
    """Un vecteur moyen par classe, à partir de plusieurs formulations."""
    noms, vecteurs = [], []
    for nom, textes in prompts.items():
        with torch.no_grad():
            v = model.encode_text(tokenizer(textes), normalize=True).numpy()
        moyenne = v.mean(axis=0)
        vecteurs.append(moyenne / np.linalg.norm(moyenne))
        noms.append(nom)
    return noms, np.stack(vecteurs)


def _empreinte() -> str:
    """Identifie le jeu de prompts : si tu les modifies, le cache est ignoré."""
    contenu = json.dumps(
        {"couleur": PROMPTS_COULEUR, "longueur": PROMPTS_LONGUEUR,
         "famille": PROMPTS_FAMILLE},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(contenu.encode("utf-8")).hexdigest()[:16]


def _lire_cache(empreinte: str):
    if not CACHE_ATTRIBUTS.exists():
        return None
    try:
        archive = np.load(CACHE_ATTRIBUTS, allow_pickle=False)
        if str(archive["empreinte"].item()) != empreinte:
            return None
        return {
            groupe: ([str(n) for n in archive[f"{groupe}_noms"]],
                     archive[f"{groupe}_vecteurs"])
            for groupe in GROUPES
        }
    except Exception as erreur:
        print(f"cache d'attributs illisible ({erreur}), recalcul")
        return None


def _ecrire_cache(prepare: dict, empreinte: str) -> None:
    donnees = {"empreinte": np.array(empreinte)}
    for groupe, (noms, vecteurs) in prepare.items():
        donnees[f"{groupe}_noms"] = np.array(noms)
        donnees[f"{groupe}_vecteurs"] = vecteurs
    try:
        CACHE_ATTRIBUTS.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE_ATTRIBUTS, **donnees)
    except Exception as erreur:
        # Un cache non écrit coûte du temps au prochain démarrage, rien de plus.
        print(f"cache d'attributs non enregistré ({erreur})")


def preparer(model, tokenizer) -> dict:
    """Les vecteurs de classes, lus depuis le cache ou calculés puis gravés."""
    empreinte = _empreinte()

    depuis_cache = _lire_cache(empreinte)
    if depuis_cache is not None:
        return depuis_cache

    prepare = {
        "couleur": vecteurs_classes(model, tokenizer, PROMPTS_COULEUR),
        "longueur": vecteurs_classes(model, tokenizer, PROMPTS_LONGUEUR),
        "famille": vecteurs_classes(model, tokenizer, PROMPTS_FAMILLE),
    }
    _ecrire_cache(prepare, empreinte)
    return prepare


def predire(vecteur, classes, marge: float = MARGE):
    """Classe la plus proche, ou None si la décision n'est pas nette."""
    noms, matrice = classes
    scores = vecteur @ matrice.T
    ordre = np.argsort(-scores)
    if len(ordre) > 1 and scores[ordre[0]] - scores[ordre[1]] < marge:
        return None
    return noms[ordre[0]]


def attributs_de_la_requete(vecteur, prepare: dict) -> dict:
    """Couleur et longueur devinées à partir du vecteur de la requête."""
    famille = predire(vecteur, prepare["famille"])
    longueur = None
    if famille in {"bas", "robes"}:
        longueur = predire(vecteur, prepare["longueur"])
    return {
        "famille": famille,
        "couleur": predire(vecteur, prepare["couleur"]),
        "longueur": longueur,
    }


def reclasser(resultats: list, attendus: dict, n: int) -> list:
    """Remonte les produits dont les attributs correspondent à la requête."""
    def note(r):
        score = r["score"]
        if attendus.get("couleur") and r.get("couleur_img") == attendus["couleur"]:
            score += BONUS_COULEUR
        if attendus.get("longueur") and r.get("longueur_img") == attendus["longueur"]:
            score += BONUS_LONGUEUR
        return score

    return sorted(resultats, key=note, reverse=True)[:n]

NEUTRES = {"noir", "blanc", "gris", "beige", "marron"}

# Rapports mesurés sur 1 456 vraies tenues Polyvore : fréquence réelle / hasard.
# Au-dessus de 1 : association recherchée. En dessous : association évitée.
LIFTS_PAIRES = {
    ("beige", "blanc"):  1.34,
    ("beige", "marron"): 1.19,
    ("bleu", "blanc"):   1.08,
    ("beige", "bleu"):   0.92,
    ("blanc", "noir"):   0.85,
    ("blanc", "marron"): 0.75,
    ("bleu", "marron"):  0.75,
    ("bleu", "noir"):    0.74,
    ("marron", "noir"):  0.52,
    ("beige", "vert"):   0.50,
    ("noir", "rouge"):   0.49,
    ("beige", "gris"):   0.48,
    ("blanc", "vert"):   0.47,
    ("bleu", "vert"):    0.35,
    ("marron", "rouge"): 0.32,
    ("noir", "vert"):    0.27,
}

POIDS_PAIRE = 0.020
PENALITE_VIVE = 0.015


def bonus_couleur_tenue(couleurs) -> float:
    """Note l'harmonie d'un ensemble de couleurs, d'après les tenues réelles."""
    couleurs = [c for c in couleurs if c]
    if len(couleurs) < 2:
        return 0.0

    total = 0.0
    for i, a in enumerate(couleurs):
        for b in couleurs[i + 1:]:
            if a == b:
                continue
            lift = LIFTS_PAIRES.get(tuple(sorted((a, b))))
            if lift:
                # Le logarithme rend le bonus symétrique : ×2 récompense
                # autant que ÷2 pénalise.
                total += POIDS_PAIRE * math.log(lift)

    vives = len({c for c in couleurs if c not in NEUTRES})
    total -= PENALITE_VIVE * max(0, vives - 1)
    return total