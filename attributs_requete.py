"""Prédiction des attributs d'une requête, et reclassement des résultats."""

import numpy as np
import torch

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


def preparer(model, tokenizer) -> dict:
    """À appeler une fois au démarrage."""
    return {
        "couleur": vecteurs_classes(model, tokenizer, PROMPTS_COULEUR),
        "longueur": vecteurs_classes(model, tokenizer, PROMPTS_LONGUEUR),
        "famille": vecteurs_classes(model, tokenizer, PROMPTS_FAMILLE),
    }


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