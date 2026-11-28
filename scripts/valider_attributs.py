"""Prédit longueur et couleur depuis l'image, et compare aux titres."""

import io
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import open_clip
import torch
from dotenv import load_dotenv
from PIL import Image
from supabase import create_client

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"
PAR_VALEUR = 120          # produits échantillonnés par valeur d'attribut
LOT = 32

PROMPTS_LONGUEUR = {
    "court": [
        "short shorts, well above the knee",
        "a very short garment showing the legs",
        "a mini skirt",
    ],
    "mi_long": [
        "a knee-length garment",
        "cropped trousers ending at the calf",
        "a midi skirt reaching mid-calf",
    ],
    "long": [
        "full-length trousers reaching the ankles",
        "a long garment down to the floor",
        "a maxi dress",
    ],
}

PROMPTS_COULEUR = {
    couleur: [f"a {mot} piece of clothing", f"a {mot} garment on a white background"]
    for couleur, mot in {
        "noir": "black", "blanc": "white", "gris": "grey",
        "bleu": "blue", "marron": "brown", "rouge": "red",
        "vert": "green", "beige": "beige",
    }.items()
}

# Teintes de référence en RVB, pour la méthode par pixels
REPERES_RVB = {
    "noir": (25, 25, 25), "blanc": (242, 242, 242), "gris": (135, 135, 135),
    "bleu": (45, 85, 185), "marron": (110, 70, 40), "rouge": (190, 40, 40),
    "vert": (60, 130, 70), "beige": (215, 200, 170),
}


# ---------------------------------------------------------------- outils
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


def couleur_par_pixels(image: Image.Image) -> str:
    """Couleur dominante, en ignorant le fond blanc des photos produit."""
    petite = np.asarray(image.resize((64, 64))).reshape(-1, 3).astype(float)
    clair = petite.min(axis=1) > 225          # pixels quasi blancs = fond
    utiles = petite[~clair] if (~clair).sum() > 50 else petite
    moyenne = utiles.mean(axis=0)
    return min(
        REPERES_RVB,
        key=lambda nom: np.linalg.norm(moyenne - np.array(REPERES_RVB[nom])),
    )


def telecharger(ligne):
    try:
        octets = httpx.get(ligne["url_image"], timeout=20, follow_redirects=True).content
        return ligne, Image.open(io.BytesIO(octets)).convert("RGB")
    except Exception:
        return ligne, None


def echantillon(champ: str, valeurs: list, familles=None):
    """Produits dont l'attribut est connu par le titre."""
    resultat = []
    for valeur in valeurs:
        requete = (
            sb.table("attributs")
            .select("id, couleur, longueur, produits(titre, url_image, categorie)")
            .eq(champ, valeur)
            .limit(PAR_VALEUR * 3)
        )
        lignes = requete.execute().data
        gardees = []
        for ligne in lignes:
            produit = ligne.get("produits") or {}
            if not produit.get("url_image"):
                continue
            if familles and FAMILLE_DE.get(produit.get("categorie")) not in familles:
                continue
            gardees.append({
                "id": ligne["id"],
                "attendu": valeur,
                "url_image": produit["url_image"],
            })
            if len(gardees) >= PAR_VALEUR:
                break
        resultat.extend(gardees)
    return resultat


FAMILLE_DE = {
    ligne["categorie"]: ligne["famille"]
    for ligne in sb.table("familles").select("categorie, famille").execute().data
}

print("Chargement du modèle...")
model, _, preprocess = open_clip.create_model_and_transforms(MODELE)
tokenizer = open_clip.get_tokenizer(MODELE)
model.eval()


def evaluer(titre_essai, produits, prompts, avec_pixels=False):
    noms, matrice = vecteurs_classes(model, tokenizer, prompts)
    print(f"\n### {titre_essai} — {len(produits)} produits")

    with ThreadPoolExecutor(max_workers=8) as pool:
        charges = [(l, im) for l, im in pool.map(telecharger, produits) if im is not None]

    justes_modele, justes_pixels, total = 0, 0, 0
    confusion = defaultdict(Counter)

    for debut in range(0, len(charges), LOT):
        morceau = charges[debut:debut + LOT]
        tenseur = torch.stack([preprocess(im) for _, im in morceau])
        with torch.no_grad():
            v = model.encode_image(tenseur, normalize=True).numpy()
        predictions = [noms[i] for i in (v @ matrice.T).argmax(axis=1)]

        for (ligne, image), prediction in zip(morceau, predictions):
            total += 1
            confusion[ligne["attendu"]][prediction] += 1
            justes_modele += prediction == ligne["attendu"]
            if avec_pixels:
                justes_pixels += couleur_par_pixels(image) == ligne["attendu"]

    print(f"  modèle  : {justes_modele / total:.1%}")
    if avec_pixels:
        print(f"  pixels  : {justes_pixels / total:.1%}")
    print(f"  hasard  : {1 / len(noms):.1%}")
    print("\n  attendu -> prédit par le modèle")
    for attendu, compteur in confusion.items():
        detail = ", ".join(f"{p} {n}" for p, n in compteur.most_common(3))
        print(f"    {attendu:<10} {detail}")


evaluer(
    "LONGUEUR (bas et robes)",
    echantillon("longueur", ["court", "mi_long", "long"], familles={"bas", "robes"}),
    PROMPTS_LONGUEUR,
)

evaluer(
    "COULEUR",
    echantillon("couleur", list(REPERES_RVB)),
    PROMPTS_COULEUR,
    avec_pixels=True,
)