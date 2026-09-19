"""Déduit couleur, matière, coupe et longueur à partir des titres."""

import os
import re
import time
from collections import Counter

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

# Les motifs sont testés dans l'ordre : le premier trouvé gagne.
COULEURS = {
    "noir":       ["noir", "noire", "black"],
    "blanc":      ["blanc", "blanche", "white", "ecru", "écru"],
    "gris":       ["gris", "grise", "grey", "gray", "anthracite"],
    "bleu":       ["bleu", "bleue", "blue", "denim clair"],
    "marine":     ["marine", "navy"],
    "rouge":      ["rouge", "red", "bordeaux", "burgundy"],
    "vert":       ["vert", "verte", "green", "kaki", "khaki"],
    "marron":     ["marron", "brown", "camel", "chocolat", "cognac"],
    "beige":      ["beige", "taupe", "sable", "creme", "crème", "cream"],
    "rose":       ["rose", "pink", "fuchsia"],
    "jaune":      ["jaune", "yellow", "moutarde"],
    "violet":     ["violet", "purple", "mauve", "lilas"],
    "orange":     ["orange", "corail"],
    "multicolore":["multicolore", "imprime", "imprimé", "print", "fleuri", "raye", "rayé"],
}

MATIERES = {
    "cuir":     ["cuir", "leather", "agneau", "vachette"],
    "jean":     ["jean", "denim"],
    "laine":    ["laine", "wool", "cachemire", "cashmere", "mohair", "maille"],
    "coton":    ["coton", "cotton", "jersey"],
    "lin":      ["lin ", "linen"],
    "soie":     ["soie", "silk", "satin"],
    "synthetique": ["polyester", "nylon", "acrylique", "viscose", "elasthanne"],
    "velours":  ["velours", "velvet", "corduroy", "velours cotele"],
}

COUPES = {
    "ajuste":   ["slim", "skinny", "ajuste", "ajusté", "cintre", "cintré", "fitted", "moulant"],
    "droit":    ["droit", "straight", "regular", "classique"],
    "large":    ["large", "ample", "oversize", "loose", "baggy", "relaxed", "wide"],
}

LONGUEURS = {
    "court":    ["court", "courte", "short", "mini", "crop", "cropped"],
    "mi_long":  ["mi-long", "midi", "genou", "knee", "3/4", "capri"],
    "long":     ["long", "longue", "maxi", "cheville", "ankle", "full length"],
}


def trouver(titre: str, regles: dict):
    for valeur, motifs in regles.items():
        for motif in motifs:
            if re.search(r"\b" + re.escape(motif), titre):
                return valeur
    return None


# --- Lecture des titres, par pages ------------------------------------
produits, debut = [], 0
while True:
    lot = (
        sb.table("produits")
        .select("id, titre")
        .eq("source", "ebay")
        .range(debut, debut + 999)
        .execute()
    ).data
    if not lot:
        break
    produits.extend(lot)
    debut += 1000
    print(f"  lecture : {len(produits)}", end="\r")

print(f"\n{len(produits)} produits à analyser.\n")

# --- Extraction --------------------------------------------------------
lignes = []
compteurs = {"couleur": Counter(), "matiere": Counter(),
             "coupe": Counter(), "longueur": Counter()}

for produit in produits:
    titre = (produit["titre"] or "").lower()
    valeurs = {
        "couleur": trouver(titre, COULEURS),
        "matiere": trouver(titre, MATIERES),
        "coupe": trouver(titre, COUPES),
        "longueur": trouver(titre, LONGUEURS),
    }
    for champ, valeur in valeurs.items():
        compteurs[champ][valeur or "(aucun)"] += 1
    lignes.append({"id": produit["id"], **valeurs})

# --- Écriture ----------------------------------------------------------
for debut in range(0, len(lignes), 500):
    morceau = lignes[debut:debut + 500]
    for essai in range(4):
        try:
            sb.table("attributs").upsert(morceau).execute()
            break
        except Exception as erreur:
            print(f"  échec ({str(erreur)[:50]})")
            time.sleep(2 ** essai)
    print(f"  écriture : {min(debut + 500, len(lignes))}/{len(lignes)}", end="\r")

# --- Couverture --------------------------------------------------------
print("\n\n=== Couverture ===")
for champ, compteur in compteurs.items():
    connus = len(produits) - compteur["(aucun)"]
    print(f"\n{champ} : {connus / len(produits):.0%} renseignés")
    for valeur, nombre in compteur.most_common(6):
        if valeur != "(aucun)":
            print(f"    {valeur:<14} {nombre}")