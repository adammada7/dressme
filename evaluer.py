"""Mesure le reclassement contre la couleur annoncée dans les titres."""

import os

import numpy as np
import open_clip
from dotenv import load_dotenv
from supabase import create_client

from attributs_requete import attributs_de_la_requete, preparer, reclasser

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

PAR_CATEGORIE = 8
K = 10
FACTEUR = 5
MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"

print("Chargement du modèle...")
model, _, _ = open_clip.create_model_and_transforms(MODELE)
tokenizer = open_clip.get_tokenizer(MODELE)
model.eval()
prepare = preparer(model, tokenizer)


def vecteur(valeur):
    if isinstance(valeur, str):
        return np.array([float(x) for x in valeur.strip("[]").split(",")])
    return np.array(valeur)


categories = sorted({
    l["categorie"] for l in sb.table("familles").select("categorie").execute().data
})

echantillon = []
for categorie in categories:
    lot = (
        sb.table("produits")
        .select("id, categorie, embedding")
        .eq("source", "ebay")
        .eq("categorie", categorie)
        .limit(PAR_CATEGORIE)
        .execute()
    ).data
    echantillon.extend(lot)

# Vérité indépendante : la couleur écrite par le vendeur dans le titre.
identifiants = [p["id"] for p in echantillon]
couleur_titre = {}
for debut in range(0, len(identifiants), 200):
    lot = (
        sb.table("attributs")
        .select("id, couleur")
        .in_("id", identifiants[debut:debut + 200])
        .execute()
    ).data
    couleur_titre.update({l["id"]: l["couleur"] for l in lot})

avec_verite = [p for p in echantillon if couleur_titre.get(p["id"])]
print(f"{len(echantillon)} requêtes, dont {len(avec_verite)} avec une couleur "
      f"connue par le titre.\n")

mesures = {"sans": {"cat": [], "coul": []}, "avec": {"cat": [], "coul": []}}
juste, tentees = 0, 0

for n, produit in enumerate(echantillon, 1):
    v = vecteur(produit["embedding"])
    verite = couleur_titre.get(produit["id"])

    brut = sb.rpc("chercher_produits", {
        "requete": v.tolist(),
        "n": K * FACTEUR,
        "achetables_seulement": True,
    }).execute().data
    brut = [r for r in brut if r["id"] != produit["id"]]
    if not brut:
        continue

    attendus = attributs_de_la_requete(v, prepare)

    if verite and attendus.get("couleur"):
        tentees += 1
        juste += attendus["couleur"] == verite

    for nom, liste in (("sans", brut[:K]), ("avec", reclasser(brut, attendus, K))):
        mesures[nom]["cat"].append(
            sum(1 for r in liste if r["categorie"] == produit["categorie"]) / len(liste)
        )
        if verite:
            # On ne compte que les résultats dont la couleur est connue par le titre.
            connus = [r for r in liste if r.get("couleur_titre")]
            if connus:
                mesures[nom]["coul"].append(
                    sum(1 for r in connus if r["couleur_titre"] == verite) / len(connus)
                )

    if n % 25 == 0:
        print(f"  {n}/{len(echantillon)}", end="\r")

print()
if tentees:
    print(f"Couleur de la requête devinée juste : {juste / tentees:.1%} "
          f"(sur {tentees} requêtes décidées)\n")

for nom in ("sans", "avec"):
    cat, coul = mesures[nom]["cat"], mesures[nom]["coul"]
    print(f"{nom.upper():>5} reclassement — "
          f"catégorie {sum(cat) / len(cat):.1%}   "
          f"couleur (titres) {sum(coul) / len(coul):.1%}")