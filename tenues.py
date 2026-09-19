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

_familles = None


def _table_familles(sb) -> dict:
    """Correspondance catégorie -> famille, chargée une seule fois."""
    global _familles
    if _familles is None:
        lignes = sb.table("familles").select("categorie, famille").execute().data
        _familles = {l["categorie"]: l["famille"] for l in (lignes or [])}
    return _familles


def _vecteur(valeur):
    if isinstance(valeur, str):
        return np.array([float(x) for x in valeur.strip("[]").split(",")])
    return np.array(valeur)


def _sans_embedding(piece: dict) -> dict:
    """Copie de la pièce sans son embedding (inutile côté client, et volumineux)."""
    return {cle: valeur for cle, valeur in piece.items() if cle != "embedding"}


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
    if isinstance(attributs, list):
        attributs = attributs[0] if attributs else {}
    piece["famille"] = attributs.get("famille_img")
    piece["genre"] = attributs.get("genre") or "unisexe"
    piece["couleur"] = attributs.get("couleur_img")

    if not piece["famille"]:
        piece["famille"] = _table_familles(sb).get(piece["categorie"], "hauts")

    return piece


def _candidats(sb, v, famille: str, genre: str, exclus: set):
    reponse = sb.rpc("chercher_produits", {
        "requete": v.tolist(),
        "n": CANDIDATS + len(exclus),
        "achetables_seulement": True,
        "famille_voulue": famille,
        "genre_voulu": None if genre == "unisexe" else genre,
    }).execute().data or []

    restants = [r for r in reponse if r["id"] not in exclus]

    # La famille vient du modèle image (~92 % de précision). On ne garde que les
    # pièces dont la catégorie textuelle confirme ce verdict : deux sources
    # indépendantes d'accord se trompent beaucoup moins souvent qu'une seule.
    table = _table_familles(sb)
    confirmes = [
        r for r in restants
        if table.get(r.get("categorie")) in (None, famille)
    ]

    # Si le croisement ne laisse rien, mieux vaut une tenue imparfaite que pas
    # de tenue du tout.
    retenus = confirmes or restants
    return retenus[:CANDIDATS]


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
    signatures = set()

    for k in range(n_tenues):
        pieces = _composer_une(sb, depart, decalage=k * 2)
        if len(pieces) < 2:
            continue

        signature = tuple(sorted(p["id"] for p in pieces))
        if signature in signatures:
            continue
        signatures.add(signature)

        tenues.append({
            "pieces": [_sans_embedding(p) for p in pieces],
            "harmonie": round(
                bonus_couleur_tenue([p.get("couleur") for p in pieces]), 4
            ),
            "total": round(
                sum(float(p["prix"]) for p in pieces if p.get("prix")), 2
            ),
        })

    return tenues
