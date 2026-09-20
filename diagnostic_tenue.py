"""Montre ce que le filtre de cohérence voit réellement.

    python diagnostic_tenue.py ebay_v1_236786618641_0

Affiche, pour chaque emplacement, les candidats renvoyés par la base avec
leur catégorie et la famille que cette catégorie implique. C'est le seul
moyen de savoir si le filtre travaille sur des données complètes.
"""

import os
import sys

import numpy as np
from dotenv import load_dotenv
from supabase import create_client

import tenues

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_ANON_KEY"])

identifiant = sys.argv[1] if len(sys.argv) > 1 else None
if not identifiant:
    lignes = (sb.table("produits").select("id, titre")
              .eq("source", "ebay").limit(1).execute()).data
    identifiant = lignes[0]["id"]
    print(f"(aucun id donné, on prend {identifiant})\n")

depart = tenues.piece_complete(sb, identifiant)
if depart is None:
    sys.exit(f"pièce {identifiant} introuvable")

print(f"DÉPART  {depart['titre']}")
print(f"        catégorie   {depart['categorie']}")
print(f"        famille_img {depart['famille']}")
print(f"        genre       {depart['genre']}\n")

table = tenues._table_familles(sb)
print(f"table familles : {len(table)} catégories connues\n")

vecteur = tenues._vecteur(depart["embedding"])

for emplacement in tenues.GABARITS.get(depart["famille"], []):
    brut = sb.rpc("chercher_produits", {
        "requete": vecteur.tolist(),
        "n": 10,
        "achetables_seulement": True,
        "famille_voulue": emplacement,
        "genre_voulu": None if depart["genre"] == "unisexe" else depart["genre"],
    }).execute().data or []

    print(f"--- emplacement « {emplacement} » : {len(brut)} candidats")
    if brut:
        print(f"    colonnes renvoyées par la RPC : {sorted(brut[0])}")

    avec_scores = tenues.avec_qualite_photo(sb, brut)
    manquants = sum(1 for r in avec_scores if r.get("fond_clair") is None)
    beaux = sum(1 for r in avec_scores if (r.get("fond_clair") or 0) >= tenues.SEUIL_PHOTO)
    apres = tenues.bien_photographies(avec_scores)
    print(f"    photos : {beaux} au-dessus de {tenues.SEUIL_PHOTO}, "
          f"{manquants} sans score -> {len(apres)} retenus après filtre")
    if manquants == len(avec_scores) and avec_scores:
        print("    ATTENTION : aucun score lu. La colonne fond_clair est-elle")
        print("    remplie, et anon a-t-il le droit de lire attributs ?")

    for r in brut[:6]:
        categorie = r.get("categorie")
        selon_categorie = table.get(categorie)
        if selon_categorie == emplacement:
            verdict = "confirmé"
        elif selon_categorie is None:
            verdict = "CATÉGORIE ABSENTE"
        else:
            verdict = f"CONTREDIT (catégorie -> {selon_categorie})"
        photo = r.get("fond_clair")
        photo = f"{photo:.2f}" if photo is not None else "  ? "
        print(f"    {verdict:<34} photo {photo}  {str(categorie):<20} "
              f"{str(r.get('titre'))[:38]}")
    print()
