"""Composition de tenues à partir d'une pièce."""

import numpy as np

from attributs_requete import bonus_couleur_tenue

CANDIDATS = 25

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


def _vecteur(valeur):
    if isinstance(valeur, str):
        return np.array([float(x) for x in valeur.strip("[]").split(",")])
    return np.array(valeur)


def piece_complete(sb, identifiant: str):
    """Une pièce avec son embedding, sa famille déduite, son genre, sa couleur."""
    lignes = (
        sb.table("produits")
        .select("id, titre, categorie, prix, devise, url_achat, url_image, source,"
                " embedding, attributs(famille_img, genre, couleur_img)")
        .eq("id", identifiant)
        .execute()
    ).data
    if not lignes:
        return None

    piece = lignes[0]
    attributs = piece.pop("attributs", None) or {}
    piece["famille"] = attributs.get("famille_img")
    piece["genre"] = attributs.get("genre") or "unisexe"
    piece["couleur"] = attributs.get("couleur_img")

    if not piece["famille"]:
        repli = (
            sb.table("familles").select("famille")
            .eq("categorie", piece["categorie"]).execute()
        ).data
        piece["famille"] = repli[0]["famille"] if repli else "hauts"

    return piece


def _candidats(sb, v, famille: str, genre: str, exclus: set):
    reponse = sb.rpc("chercher_produits", {
        "requete": v.tolist(),
        "n": CANDIDATS + len(exclus),
        "achetables_seulement": True,
        "famille_voulue": famille,
        "genre_voulu": None if genre == "unisexe" else genre,
    }).execute().data
    return [r for r in reponse if r["id"] not in exclus][:CANDIDATS]


def _composer_une(sb, depart: dict, decalage: int) -> list:
    genre = depart["genre"]
    gabarit = GABARITS.get(depart["famille"], ["hauts", "bas", "chaussures"])

    pieces = [depart]
    vecteurs = [_vecteur(depart["embedding"])]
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

        proposes = _candidats(sb, centre, emplacement, genre, exclus)
        if not proposes:
            continue

        proposes.sort(
            key=lambda r: r["score"]
            + bonus_couleur_tenue(couleurs + [r.get("couleur_img")]),
            reverse=True,
        )

        choisi = proposes[min(decalage, len(proposes) - 1)]
        complet = piece_complete(sb, choisi["id"])
        if not complet:
            continue

        pieces.append(complet)
        vecteurs.append(_vecteur(complet["embedding"]))
        couleurs.append(complet["couleur"])
        exclus.add(complet["id"])
        familles_prises.add(emplacement)

    return pieces


def composer_tenues(sb, produit_id: str, n_tenues: int = 3):
    """Renvoie n_tenues variantes autour d'une pièce, ou None si elle n'existe pas."""
    depart = piece_complete(sb, produit_id)
    if depart is None:
        return None

    tenues = []
    for k in range(n_tenues):
        pieces = _composer_une(sb, depart, decalage=k * 2)
        if len(pieces) < 2:
            continue
        for piece in pieces:
            piece.pop("embedding", None)      # inutile côté client, et volumineux
        tenues.append({
            "pieces": pieces,
            "harmonie": round(
                bonus_couleur_tenue([p.get("couleur") for p in pieces]), 4
            ),
            "total": round(
                sum(float(p["prix"]) for p in pieces if p.get("prix")), 2
            ),
        })
    return tenues