"""Compose des tenues cohérentes autour d'une pièce."""

import os
import sys
import webbrowser
from pathlib import Path

import numpy as np
import open_clip
import torch
from dotenv import load_dotenv
from supabase import create_client

from attributs_requete import bonus_couleur_tenue

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"
N_TENUES = 5
CANDIDATS = 25          # plus large, puisqu'on reclasse ensuite sur la couleur

GABARITS = {
    "hauts":       ["bas", "chaussures", "vestes"],
    "bas":         ["hauts", "chaussures", "vestes"],
    "robes":       ["chaussures", "vestes", "accessoires"],
    "vestes":      ["hauts", "bas", "chaussures"],
    "chaussures":  ["hauts", "bas", "vestes"],
    "accessoires": ["hauts", "bas", "chaussures"],
}

INCOMPATIBLES = {
    "robes": {"hauts", "bas"},
    "hauts": {"robes"},
    "bas": {"robes"},
}


def vecteur(valeur):
    if isinstance(valeur, str):
        return np.array([float(x) for x in valeur.strip("[]").split(",")])
    return np.array(valeur)


def produit_complet(identifiant: str):
    lignes = (
        sb.table("produits")
        .select("id, titre, categorie, prix, devise, url_achat, url_image, embedding,"
                " attributs(famille_img, genre, couleur_img)")
        .eq("id", identifiant)
        .execute()
    ).data
    if not lignes:
        return None

    produit = lignes[0]
    attributs = produit.pop("attributs", None) or {}
    produit["famille"] = attributs.get("famille_img")
    produit["genre"] = attributs.get("genre") or "unisexe"
    produit["couleur"] = attributs.get("couleur_img")

    if not produit["famille"]:
        repli = (
            sb.table("familles").select("famille")
            .eq("categorie", produit["categorie"]).execute()
        ).data
        produit["famille"] = repli[0]["famille"] if repli else "hauts"

    return produit


def candidats(v, famille: str, genre: str, exclus: set):
    reponse = sb.rpc("chercher_produits", {
        "requete": v.tolist(),
        "n": CANDIDATS + len(exclus),
        "achetables_seulement": True,
        "famille_voulue": famille,
        "genre_voulu": None if genre == "unisexe" else genre,
    }).execute().data
    return [r for r in reponse if r["id"] not in exclus][:CANDIDATS]


def composer(depart: dict, decalage: int) -> list:
    genre = depart["genre"]
    gabarit = GABARITS.get(depart["famille"], ["hauts", "bas", "chaussures"])

    pieces = [depart]
    vecteurs = [vecteur(depart["embedding"])]
    couleurs = [depart["couleur"]]
    exclus = {depart["id"]}
    familles_prises = {depart["famille"]}

    for emplacement in gabarit:
        if emplacement in familles_prises:
            continue
        if any(emplacement in INCOMPATIBLES.get(f, set()) for f in familles_prises):
            continue

        centre = np.mean(vecteurs, axis=0)
        centre = centre / np.linalg.norm(centre)

        proposes = candidats(centre, emplacement, genre, exclus)
        if not proposes:
            continue

        # Similarité visuelle + harmonie de couleurs avec la tenue en cours.
        proposes.sort(
            key=lambda r: r["score"]
            + bonus_couleur_tenue(couleurs + [r.get("couleur_img")]),
            reverse=True,
        )

        choisi = proposes[min(decalage, len(proposes) - 1)]
        complet = produit_complet(choisi["id"])
        if not complet:
            continue

        pieces.append(complet)
        vecteurs.append(vecteur(complet["embedding"]))
        couleurs.append(complet["couleur"])
        exclus.add(complet["id"])
        familles_prises.add(emplacement)

    return pieces


# ---------------------------------------------------------------- entrée

if len(sys.argv) < 2:
    sys.exit('Usage : python composer.py <id>   ou   python composer.py "a denim jacket"')

argument = sys.argv[1]
depart = produit_complet(argument)

if depart is None:
    print("Recherche de la pièce de départ...")
    model, _, _ = open_clip.create_model_and_transforms(MODELE)
    tokenizer = open_clip.get_tokenizer(MODELE)
    model.eval()
    with torch.no_grad():
        v = model.encode_text(tokenizer([argument]), normalize=True)[0].numpy()
    trouves = sb.rpc("chercher_produits", {
        "requete": v.tolist(), "n": 1, "achetables_seulement": True,
    }).execute().data
    if not trouves:
        sys.exit("Aucune pièce de départ trouvée.")
    depart = produit_complet(trouves[0]["id"])

print(f"Départ : {depart['titre'][:65]}")
print(f"         {depart['famille']} · {depart['genre']} · {depart['couleur']}\n")

# ---------------------------------------------------------------- sortie

def carte(p: dict, principale=False) -> str:
    prix = f"{float(p['prix']):.2f} €" if p.get("prix") else ""
    bordure = "2px solid #111" if principale else "1px solid #e3e3e8"
    return f"""
    <figure style="margin:0;width:152px;border:{bordure};border-radius:12px;
                   overflow:hidden;font:12px/1.4 sans-serif">
      <img src="{p['url_image']}" style="width:100%;aspect-ratio:1;object-fit:contain;
           background:#fff;display:block">
      <figcaption style="padding:8px">
        <div style="color:#8a8a90;font-size:10px;text-transform:uppercase">
          {p.get('famille','?')} · {p.get('couleur','?')}</div>
        <div style="height:32px;overflow:hidden">{p['titre'][:55]}</div>
        <div style="font-weight:600;margin-top:4px">{prix}</div>
        <a href="{p.get('url_achat') or '#'}" target="_blank" rel="sponsored noopener"
           style="display:block;margin-top:6px;padding:5px;text-align:center;
           background:#111;color:#fff;border-radius:7px;text-decoration:none">Acheter</a>
      </figcaption>
    </figure>"""


blocs = []
for k in range(N_TENUES):
    pieces = composer(depart, decalage=k * 2)
    total = sum(float(p["prix"]) for p in pieces if p.get("prix"))
    harmonie = bonus_couleur_tenue([p.get("couleur") for p in pieces])
    cartes = "".join(carte(p, principale=(i == 0)) for i, p in enumerate(pieces))
    blocs.append(f"""
      <section style="margin-bottom:34px">
        <h3 style="font:600 15px sans-serif">Tenue {k + 1}
          <span style="font-weight:400;color:#8a8a90">— {total:.2f} €
          · harmonie {harmonie:+.3f}</span></h3>
        <div style="display:flex;gap:12px;flex-wrap:wrap">{cartes}</div>
      </section>""")
    print(f"  tenue {k + 1} : {len(pieces)} pièces, harmonie {harmonie:+.3f}")

Path("tenues.html").write_text(
    f"<body style='font-family:sans-serif;padding:24px;max-width:1000px;margin:auto'>"
    f"<h2>Tenues autour de : {depart['titre'][:65]}</h2>{''.join(blocs)}</body>",
    encoding="utf-8",
)
webbrowser.open(Path("tenues.html").resolve().as_uri())