"""Montre ce que chaque vecteur de style attire réellement dans le catalogue.

    python valider_styles.py

Pour chaque style, on interroge la base avec le seul vecteur du style et on
regarde les catégories qui remontent. La catégorie vient du vendeur, pas du
modèle : elle n'a donc pas vu nos formulations, et peut les contredire.

Ce n'est pas une mesure d'exactitude — nous n'avons aucune vérité terrain sur
le style. C'est un détecteur d'absurdité : si « sport » fait remonter des
blazers, la formulation est à revoir, et on le voit sans discuter.
"""

import os
from collections import Counter

import open_clip
from dotenv import load_dotenv
from supabase import create_client

from attributs_requete import preparer

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_ANON_KEY"])

MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"
COMBIEN = 40

print("Chargement du modèle...")
model, _, _ = open_clip.create_model_and_transforms(MODELE)
model.eval()
tokenizer = open_clip.get_tokenizer(MODELE)

# On valide exactement ce que l'API utilise, projection orthogonale comprise,
# et pas une version recalculée à côté qui pourrait diverger. preparer()
# affiche au passage le résidu de chaque style et écarte les trop faibles.
noms, matrice = preparer(model, tokenizer)["style"]
print(f"\n{len(noms)} styles retenus\n")

familles = {
    l["categorie"]: l["famille"]
    for l in (sb.table("familles").select("categorie, famille").execute().data or [])
}

resume = {}

for nom, vecteur in zip(noms, matrice):
    resultats = sb.rpc("chercher_produits", {
        "requete": vecteur.tolist(),
        "n": COMBIEN,
        "achetables_seulement": True,
    }).execute().data or []

    categories = Counter(r.get("categorie") for r in resultats)
    resume[nom] = categories

    # La répartition par famille est le vrai juge : un style qui concentre
    # tout sur une seule famille encode un type de vêtement, pas un registre.
    par_famille = Counter(familles.get(c, "?") for c in
                          (r.get("categorie") for r in resultats))
    total = sum(par_famille.values()) or 1
    reparti = "  ".join(f"{f} {n * 100 // total}%"
                        for f, n in par_famille.most_common())

    print(f"=== {nom.upper()}  ({len(resultats)} produits)")
    print(f"    familles : {reparti}")
    for categorie, nombre in categories.most_common(6):
        print(f"    {nombre:>3}  {str(categorie):<22} ({familles.get(categorie, '?')})")
    if resultats:
        print(f"    exemple : {str(resultats[0].get('titre'))[:70]}")
    print()

# Deux styles qui attirent les mêmes catégories ne différencieront jamais
# deux tenues, quel que soit le poids qu'on leur donne.
print("Recouvrement entre styles (part de catégories communes)")
if len(noms) < 2:
    print("    (pas assez de styles pour comparer)")
for i, a in enumerate(noms):
    for b in noms[i + 1:]:
        ca, cb = set(resume[a]), set(resume[b])
        if not ca or not cb:
            continue
        part = len(ca & cb) / len(ca | cb)
        marque = "  <-- trop proches" if part > 0.6 else ""
        print(f"    {a:<13} / {b:<13} {part:.0%}{marque}")
