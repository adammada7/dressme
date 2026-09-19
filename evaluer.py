"""Mesure la qualité de la recherche, par catégorie et par famille."""

import os

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

PAR_CATEGORIE = 5
K = 10
FILTRER_PAR_FAMILLE = True      # passe à True pour mesurer l'effet du filtre


def vecteur(valeur):
    if isinstance(valeur, str):
        return [float(x) for x in valeur.strip("[]").split(",")]
    return valeur


categories = sorted({
    ligne["categorie"]
    for ligne in sb.table("familles").select("categorie").execute().data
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

familles = {
    ligne["categorie"]: ligne["famille"]
    for ligne in sb.table("familles").select("categorie, famille").execute().data
}

print(f"{len(echantillon)} requêtes sur {len(categories)} catégories.")
print(f"Filtre par famille : {'activé' if FILTRER_PAR_FAMILLE else 'désactivé'}\n")

exacts, memes_familles, par_famille = [], [], {}

for n, produit in enumerate(echantillon, 1):
    famille = familles.get(produit["categorie"])

    resultats = sb.rpc("chercher_produits", {
        "requete": vecteur(produit["embedding"]),
        "n": K + 1,
        "achetables_seulement": True,
        "famille_voulue": famille if FILTRER_PAR_FAMILLE else None,
    }).execute().data

    voisins = [r for r in resultats if r["id"] != produit["id"]][:K]
    if not voisins:
        continue

    exacts.append(
        sum(1 for r in voisins if r["categorie"] == produit["categorie"]) / len(voisins)
    )
    part = sum(1 for r in voisins if r["famille"] == famille) / len(voisins)
    memes_familles.append(part)
    par_famille.setdefault(famille, []).append(part)

    if n % 25 == 0:
        print(f"  {n}/{len(echantillon)}", end="\r")

print(f"\n=== Précision catégorie @{K} : {sum(exacts) / len(exacts):.1%}")
print(f"=== Précision famille   @{K} : {sum(memes_familles) / len(memes_familles):.1%}\n")

for famille, valeurs in sorted(par_famille.items(), key=lambda t: sum(t[1]) / len(t[1])):
    print(f"  {sum(valeurs) / len(valeurs):5.1%}  {famille}  ({len(valeurs)} requêtes)")
