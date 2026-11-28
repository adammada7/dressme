"""Prédit couleur et longueur depuis l'image, pour tout le catalogue."""

import io
import os
import time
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
LOT = 32
FILS = 8

PROMPTS_LONGUEUR = {
    "court": ["short shorts, well above the knee",
              "a very short garment showing the legs", "a mini skirt"],
    "mi_long": ["a knee-length garment",
                "cropped trousers ending at the calf",
                "a midi skirt reaching mid-calf"],
    "long": ["full-length trousers reaching the ankles",
             "a long garment down to the floor", "a maxi dress"],
}

PROMPTS_COULEUR = {
    couleur: [f"a {mot} piece of clothing", f"a {mot} garment on a white background"]
    for couleur, mot in {
        "noir": "black", "blanc": "white", "gris": "grey", "bleu": "blue",
        "marron": "brown", "rouge": "red", "vert": "green", "beige": "beige",
    }.items()
}

print("Chargement du modèle...")
model, _, preprocess = open_clip.create_model_and_transforms(MODELE)
tokenizer = open_clip.get_tokenizer(MODELE)
model.eval()


def classes(prompts):
    noms, vecteurs = [], []
    for nom, textes in prompts.items():
        with torch.no_grad():
            v = model.encode_text(tokenizer(textes), normalize=True).numpy()
        moyenne = v.mean(axis=0)
        vecteurs.append(moyenne / np.linalg.norm(moyenne))
        noms.append(nom)
    return noms, np.stack(vecteurs)


NOMS_L, MAT_L = classes(PROMPTS_LONGUEUR)
NOMS_C, MAT_C = classes(PROMPTS_COULEUR)

FAMILLE_DE = {
    l["categorie"]: l["famille"]
    for l in sb.table("familles").select("categorie, famille").execute().data
}


def pages(table, colonnes, filtres=None):
    resultats, debut = [], 0
    while True:
        requete = sb.table(table).select(colonnes)
        for champ, valeur in (filtres or {}).items():
            requete = requete.eq(champ, valeur)
        lot = requete.range(debut, debut + 999).execute().data
        if not lot:
            return resultats
        resultats.extend(lot)
        debut += 1000
        print(f"  {table} : {len(resultats)}", end="\r")


produits = pages("produits", "id, url_image, categorie", {"source": "ebay"})
deja = {
    l["id"] for l in pages("attributs", "id, couleur_img")
    if l.get("couleur_img")
}
restants = [p for p in produits if p["id"] not in deja and p.get("url_image")]
print(f"\n{len(restants)} produits à traiter ({len(deja)} déjà faits).\n")


def telecharger(produit):
    try:
        octets = httpx.get(produit["url_image"], timeout=20,
                           follow_redirects=True).content
        return produit, Image.open(io.BytesIO(octets)).convert("RGB")
    except Exception:
        return produit, None


TAILLE_BLOC = 400
depart = time.time()

for debut_bloc in range(0, len(restants), TAILLE_BLOC):
    bloc = restants[debut_bloc:debut_bloc + TAILLE_BLOC]

    with ThreadPoolExecutor(max_workers=FILS) as pool:
        charges = [(p, im) for p, im in pool.map(telecharger, bloc) if im is not None]

    lignes = []
    for i in range(0, len(charges), LOT):
        morceau = charges[i:i + LOT]
        tenseur = torch.stack([preprocess(im) for _, im in morceau])
        with torch.no_grad():
            v = model.encode_image(tenseur, normalize=True).numpy()

        couleurs = (v @ MAT_C.T).argmax(axis=1)
        longueurs = (v @ MAT_L.T).argmax(axis=1)

        for (produit, _), ic, il in zip(morceau, couleurs, longueurs):
            famille = FAMILLE_DE.get(produit["categorie"])
            lignes.append({
                "id": produit["id"],
                "couleur_img": NOMS_C[ic],
                # la longueur n'a de sens que pour les bas et les robes
                "longueur_img": NOMS_L[il] if famille in {"bas", "robes"} else None,
            })

    for i in range(0, len(lignes), 500):
        for essai in range(4):
            try:
                sb.table("attributs").upsert(lignes[i:i + 500]).execute()
                break
            except Exception as erreur:
                print(f"  échec ({str(erreur)[:40]})")
                time.sleep(2 ** essai)

    faits = debut_bloc + len(bloc)
    vitesse = faits / (time.time() - depart)
    reste = (len(restants) - faits) / vitesse / 60
    print(f"  {faits}/{len(restants)}  —  ~{reste:.0f} min restantes")

print("\nTerminé.")