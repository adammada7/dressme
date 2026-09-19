"""Déduit la vraie famille (depuis l'embedding) et le genre (depuis le titre)."""

import os
import re
import time
from collections import Counter

import numpy as np
import open_clip
from dotenv import load_dotenv
from supabase import create_client

from attributs_requete import PROMPTS_FAMILLE, predire, vecteurs_classes

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"
PAGE = 500

FEMME = r"\b(femme|femmes|women|woman|women'?s|ladies|lady|dame|damen|donna|mujer|féminin|feminin)\b"
HOMME = r"\b(homme|hommes|men|man|men'?s|mens|herren|uomo|hombre|masculin)\b"

print("Chargement du modèle...")
model, _, _ = open_clip.create_model_and_transforms(MODELE)
tokenizer = open_clip.get_tokenizer(MODELE)
model.eval()
classes_famille = vecteurs_classes(model, tokenizer, PROMPTS_FAMILLE)


def genre_du_titre(titre: str, categorie: str) -> str:
    """Le titre prime ; la catégorie de recherche sert de repli."""
    for texte in (titre or "", categorie or ""):
        bas = texte.lower()
        # On teste « femme » d'abord : « women » contient « men ».
        if re.search(FEMME, bas):
            return "femme"
        if re.search(HOMME, bas):
            return "homme"
    return "unisexe"


def vecteur(valeur):
    if isinstance(valeur, str):
        return np.array([float(x) for x in valeur.strip("[]").split(",")])
    return np.array(valeur)


debut, traites = 0, 0
compteurs = {"famille": Counter(), "genre": Counter()}
depart = time.time()

while True:
    lot = (
        sb.table("produits")
        .select("id, titre, categorie, embedding")
        .eq("source", "ebay")
        .range(debut, debut + PAGE - 1)
        .execute()
    ).data
    if not lot:
        break

    lignes = []
    for produit in lot:
        famille = predire(vecteur(produit["embedding"]), classes_famille)
        genre = genre_du_titre(produit.get("titre"), produit.get("categorie"))
        compteurs["famille"][famille or "(indécis)"] += 1
        compteurs["genre"][genre] += 1
        lignes.append({
            "id": produit["id"],
            "famille_img": famille,
            "genre": genre,
        })

    for i in range(0, len(lignes), 250):
        for essai in range(4):
            try:
                sb.table("attributs").upsert(lignes[i:i + 250]).execute()
                break
            except Exception as erreur:
                print(f"  échec ({str(erreur)[:40]})")
                time.sleep(2 ** essai)

    debut += PAGE
    traites += len(lot)
    print(f"  {traites} produits — {(time.time() - depart) / 60:.0f} min", end="\r")

print("\n\nFamilles déduites de l'image :")
for nom, nombre in compteurs["famille"].most_common():
    print(f"  {nom:<14} {nombre}")

print("\nGenres :")
for nom, nombre in compteurs["genre"].most_common():
    print(f"  {nom:<14} {nombre}")