"""Composition de tenues à partir d'une pièce, du catalogue ou d'une photo."""

from collections import Counter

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

EMPLACEMENTS = tuple(GABARITS)

# Quand on ne sait pas ce qu'est la pièce de départ, on n'invente pas une
# famille : on ouvre tous les emplacements plutôt que d'en condamner un.
GABARIT_INCONNU = ["hauts", "bas", "chaussures", "vestes", "accessoires"]

INCOMPATIBLES = {
    "robes": {"hauts", "bas"},
    "hauts": {"robes"},
    "bas": {"robes"},
}

GENRES = ("homme", "femme", "unisexe")

# À quel point le style tire la recherche. Les vecteurs étant normalisés, ce
# poids se lit comme une part : trop bas, les tenues restent jumelles ; trop
# haut, la pièce de départ ne pèse plus rien. valider_styles.py aide à voir
# ce que chaque style attire avant de toucher à ce réglage.
POIDS_STYLE = 0.50

# Combien de pièces peuvent partager une couleur dans une même tenue. Sans
# ce plafond, la recherche visuelle et le bonus d'harmonie se renforcent :
# un t-shirt noir attire un bas noir, qui attire des chaussures noires.
MAX_PAR_COULEUR = 2

# À quel point une belle photo fait remonter une pièce. Le score vaut entre
# 0 et 1 ; centré sur 0,5, le bonus va donc de -POIDS_PACKSHOT/2 à +autant.
# Volontairement du même ordre que les bonus de couleur : la présentation
# compte, mais elle ne doit pas primer sur la pertinence du vêtement.
POIDS_PACKSHOT = 0.030

# Mesuré sur 23 305 produits eBay : la qualité des photos est nettement
# bimodale — 39 % à 0,0 (photos d'ambiance) et 43 % au-dessus de 0,8
# (packshots), presque rien entre les deux. Face à deux populations aussi
# séparées, un filtre tranche mieux qu'un bonus, comme pour les familles.
SEUIL_PHOTO = 0.40   # seuil validé à l'œil sur la planche de contact
MIN_APRES_PHOTO = 8   # en dessous, on rouvre aux photos médiocres

# Quelles sous-familles vont avec quel style. C'est du jugement, pas une
# mesure : ces tables sont faites pour être corrigées au fil des essais.
# Un style absent, ou une famille absente d'un style, n'impose rien.
AFFINITES = {
    "habillé": {
        "hauts":      {"chemise", "pull", "polo"},
        "bas":        {"pantalon", "chino", "jupe"},
        "vestes":     {"blazer", "manteau"},
        "chaussures": {"mocassins", "bottes", "talons"},
    },
    "streetwear": {
        "hauts":      {"sweat_capuche", "sweat", "tshirt"},
        "bas":        {"jean", "short"},
        "vestes":     {"blouson", "veste_jean", "veste_cuir", "doudoune"},
        "chaussures": {"sneakers"},
    },
    "sport": {
        "hauts":      {"tshirt", "sweat", "top"},
        "bas":        {"short", "pantalon"},
        "vestes":     {"doudoune", "blouson"},
        "chaussures": {"sneakers"},
    },
    "casual": {
        "hauts":      {"tshirt", "chemise", "polo", "pull", "sweat", "cardigan"},
        "bas":        {"jean", "chino", "short", "jupe"},
        "vestes":     {"veste_jean", "blouson", "veste_cuir"},
        "chaussures": {"sneakers", "bottes", "mocassins", "sandales"},
    },
    # « vintage » traverse tous les registres : on ne lui impose rien.
}

# Associations à éviter quel que soit le style.
INCOMPATIBLES_SOUS_FAMILLES = {
    frozenset({"blazer", "sweat_capuche"}),
    frozenset({"blazer", "short"}),
    frozenset({"doudoune", "blazer"}),
    frozenset({"doudoune", "talons"}),
    frozenset({"manteau", "short"}),
    frozenset({"talons", "sweat_capuche"}),
}

_sous_familles = None

_familles = None


def _table_familles(sb) -> dict:
    """Correspondance catégorie -> famille, chargée une seule fois."""
    global _familles
    if _familles is None:
        lignes = sb.table("familles").select("categorie, famille").execute().data
        _familles = {l["categorie"]: l["famille"] for l in (lignes or [])}
    return _familles


def _table_sous_familles(sb) -> dict:
    """Correspondance catégorie -> sous-famille, chargée une seule fois."""
    global _sous_familles
    if _sous_familles is None:
        lignes = (sb.table("sous_familles")
                  .select("categorie, sous_famille").execute()).data
        _sous_familles = {l["categorie"]: l["sous_famille"]
                          for l in (lignes or [])}
    return _sous_familles


def _vecteur(valeur):
    if isinstance(valeur, str):
        return np.array([float(x) for x in valeur.strip("[]").split(",")])
    return np.array(valeur)


def _sans_embedding(piece: dict) -> dict:
    """Copie de la pièce sans son embedding (inutile côté client, et volumineux)."""
    return {cle: valeur for cle, valeur in piece.items() if cle != "embedding"}


def piece_complete(sb, identifiant: str):
    """Une pièce du catalogue, avec embedding, famille, genre et couleur."""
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


def piece_de_photo(vecteur, famille=None, couleur=None, genre="unisexe") -> dict:
    """Une pièce de départ qui n'existe pas en base : la photo de l'utilisateur.

    Elle a la même forme qu'une pièce du catalogue, donc tout le reste de la
    composition fonctionne sans savoir d'où elle vient.
    """
    return {
        "id": "photo",
        "titre": "Ta pièce",
        "categorie": None,
        "prix": None,
        "devise": None,
        "url_achat": None,
        "url_image": None,
        "source": "photo",
        "embedding": np.asarray(vecteur).tolist(),
        "famille": famille,
        "genre": genre if genre in GENRES else "unisexe",
        "couleur": couleur,
    }


def _interroger(sb, v, famille, genre, combien):
    """Un appel à la recherche vectorielle, ou None si la base a renoncé."""
    try:
        return sb.rpc("chercher_produits", {
            "requete": v.tolist(),
            "n": combien,
            "achetables_seulement": True,
            "famille_voulue": famille,
            "genre_voulu": None if genre == "unisexe" else genre,
        }).execute().data or []
    except Exception as erreur:
        if "57014" in str(erreur) or "timeout" in str(erreur).lower():
            return None
        raise


def _candidats(sb, v, famille: str, genre: str, exclus: set,
               style=None, sous_familles_prises=frozenset()):
    # Une recherche vectorielle filtrée peut dépasser le délai autorisé par
    # Supabase. Plutôt que de faire échouer toute la tenue, on réessaie en
    # demandant moins, puis on renonce à cet emplacement seulement.
    reponse = _interroger(sb, v, famille, genre, CANDIDATS + len(exclus))
    if reponse is None:
        print(f"  recherche trop lente pour « {famille} », "
              f"nouvel essai plus court")
        reponse = _interroger(sb, v, famille, genre, 10)
    if reponse is None:
        print(f"  emplacement « {famille} » abandonné (base trop lente)")
        return []

    restants = [r for r in reponse if r["id"] not in exclus]

    # La famille vient du modèle image (~92 % de précision). On la croise avec
    # celle que donne la catégorie du vendeur : deux sources indépendantes
    # d'accord se trompent beaucoup moins souvent qu'une seule.
    #
    # Trois niveaux, du plus sûr au moins sûr. Une catégorie absente de la
    # table ne confirme rien : elle ne doit donc pas valoir confirmation,
    # seulement passer devant un désaccord franc.
    table = _table_familles(sb)
    confirmes, inconnus, contredits = [], [], []
    for r in restants:
        selon_categorie = table.get(r.get("categorie"))
        if selon_categorie == famille:
            confirmes.append(r)
        elif selon_categorie is None:
            inconnus.append(r)
        else:
            contredits.append(r)

    # On descend d'un niveau seulement s'il manque des candidats : mieux vaut
    # une tenue imparfaite que pas de tenue du tout.
    retenus = confirmes
    if len(retenus) < CANDIDATS:
        retenus = retenus + inconnus
    if not retenus:
        retenus = contredits

    retenus = _sans_associations_douteuses(sb, retenus, sous_familles_prises)
    retenus = _par_affinite(sb, retenus, famille, style)

    # La qualité de photo se lit avant de tronquer, sinon on aurait déjà
    # jeté les belles photos classées au-delà du vingt-cinquième rang.
    retenus = avec_qualite_photo(sb, retenus)
    return bien_photographies(retenus)[:CANDIDATS]


def bien_photographies(candidats):
    """Ne garde que les pièces sur fond propre, tant qu'il y en a assez."""
    if not candidats:
        return candidats or []
    bons = [r for r in candidats
            if (r.get("fond_clair") or 0) >= SEUIL_PHOTO]
    return bons if len(bons) >= MIN_APRES_PHOTO else candidats


def avec_qualite_photo(sb, candidats):
    """Attache à chaque candidat la qualité mesurée de sa photo.

    La fonction SQL de recherche ne renvoie pas cette colonne : on la lit en
    une seule requête pour tout le lot plutôt que de toucher à la fonction.
    """
    if not candidats:
        return candidats

    identifiants = [r["id"] for r in candidats]
    qualites = {}
    # Par paquets : une liste de cent identifiants dans l'URL finirait par
    # se faire refuser, et l'échec serait silencieux.
    for debut in range(0, len(identifiants), 60):
        try:
            lignes = (sb.table("attributs").select("id, fond_clair")
                      .in_("id", identifiants[debut:debut + 60])
                      .execute()).data or []
        except Exception as erreur:
            print(f"qualité photo non lue ({str(erreur)[:80]})")
            return candidats
        qualites.update({l["id"]: l.get("fond_clair") for l in lignes})

    for r in candidats:
        r["fond_clair"] = qualites.get(r["id"])
    return candidats


def bonus_photo(candidat) -> float:
    """Favorise une photo sur fond propre, sans jamais l'imposer."""
    score = candidat.get("fond_clair")
    if score is None:
        return 0.0
    return POIDS_PACKSHOT * (float(score) - 0.5)


def _sous_famille(sb, ligne) -> str:
    return _table_sous_familles(sb).get(ligne.get("categorie"))


def _sans_associations_douteuses(sb, candidats, sous_familles_prises):
    """Retire un blazer si la tenue porte déjà un sweat à capuche, etc."""
    if not sous_familles_prises:
        return candidats
    gardes = [
        r for r in candidats
        if not any(frozenset({_sous_famille(sb, r), prise})
                   in INCOMPATIBLES_SOUS_FAMILLES
                   for prise in sous_familles_prises)
    ]
    return gardes or candidats


def _par_affinite(sb, candidats, famille, style):
    """Remonte les sous-familles qui correspondent au registre du style.

    Filtre souple : si aucune pièce affine n'existe pour cet emplacement,
    on garde la liste entière plutôt que de renoncer à l'emplacement.
    """
    voulues = AFFINITES.get(style, {}).get(famille)
    if not voulues:
        return candidats
    affines = [r for r in candidats if _sous_famille(sb, r) in voulues]
    return affines or candidats


def _gabarit(depart: dict, emplacements=None) -> list:
    """Les emplacements à remplir, dans l'ordre, filtrés par la demande."""
    prevus = GABARITS.get(depart["famille"]) or GABARIT_INCONNU
    if emplacements is None:
        return list(prevus)
    voulus = set(emplacements)
    return [e for e in prevus if e in voulus]


def styles_retenus(vecteur_depart, styles, combien: int):
    """Les styles qui collent le mieux à la pièce de départ, du plus au moins.

    Un costume ne mérite pas qu'on lui propose une tenue de sport : classer
    les styles par ressemblance évite les propositions absurdes.
    """
    if not styles:
        return [(None, None)] * combien
    noms, matrice = styles
    scores = vecteur_depart @ matrice.T
    return [(noms[i], matrice[i]) for i in np.argsort(-scores)[:combien]]


def _oriente(vecteurs, vecteur_style):
    """Le centre de la tenue en cours, incliné vers le style demandé."""
    centre = np.mean(vecteurs, axis=0)
    if vecteur_style is not None:
        centre = centre + POIDS_STYLE * vecteur_style
    return centre / np.linalg.norm(centre)


def signature_piece(emplacement, sous_famille, couleur):
    """Ce qui fait qu'une pièce « refait la même chose » qu'une autre.

    Deux jeans noirs différents portent deux identifiants différents mais
    donnent la même tenue à l'œil. La sous-famille est la bonne maille :
    « men jeans » et « women jeans » sont deux catégories pour une seule
    façon de s'habiller.
    """
    return (emplacement, sous_famille, couleur)


def _composer_une(sb, depart: dict, nom_style=None, vecteur_style=None,
                  emplacements=None, deja_vues=frozenset(),
                  signatures_vues=frozenset()) -> list:
    genre = depart["genre"]

    pieces = [depart]
    vecteurs = [_vecteur(depart["embedding"])]
    couleurs = [depart["couleur"]]
    exclus = {depart["id"]} | set(deja_vues)
    familles_prises = {depart["famille"]} if depart["famille"] else set()
    sous_familles_prises = set()
    if depart.get("categorie"):
        depuis_depart = _table_sous_familles(sb).get(depart["categorie"])
        if depuis_depart:
            sous_familles_prises.add(depuis_depart)

    for emplacement in _gabarit(depart, emplacements):
        if emplacement in familles_prises:
            continue
        if any(emplacement in INCOMPATIBLES.get(f, set()) for f in familles_prises):
            continue

        proposes = _candidats(
            sb, _oriente(vecteurs, vecteur_style), emplacement, genre, exclus,
            style=nom_style, sous_familles_prises=sous_familles_prises,
        )
        if not proposes:
            continue

        proposes.sort(
            key=lambda r: r["score"]
            + bonus_couleur_tenue(couleurs + [r.get("couleur_img")])
            + bonus_photo(r),
            reverse=True,
        )

        # On écarte ce qui refait la même chose qu'une variante précédente,
        # mais on ne laisse pas l'emplacement vide pour autant.
        inedits = [
            r for r in proposes
            if signature_piece(emplacement, _sous_famille(sb, r),
                               r.get("couleur_img")) not in signatures_vues
        ] or proposes

        # Puis on borne la monochromie : une couleur déjà présente deux fois
        # ne peut pas revenir tant qu'une autre teinte fait l'affaire.
        deja = Counter(c for c in couleurs if c)
        varies = [
            r for r in inedits
            if deja[r.get("couleur_img")] < MAX_PAR_COULEUR
        ]
        choisi = (varies or inedits)[0]

        complet = piece_complete(sb, choisi["id"])
        if not complet:
            continue

        pieces.append(complet)
        vecteurs.append(_vecteur(complet["embedding"]))
        couleurs.append(complet["couleur"])
        exclus.add(complet["id"])
        familles_prises.add(emplacement)
        prise = _table_sous_familles(sb).get(complet["categorie"])
        if prise:
            sous_familles_prises.add(prise)

    return pieces


def alternatives(sb, emplacement: str, ids_contexte, exclus=(), nom_style=None,
                 vecteur_style=None, genre="unisexe", combien: int = 6) -> list:
    """D'autres pièces possibles pour un emplacement, sans changer le reste."""
    vecteurs = []
    for identifiant in ids_contexte:
        piece = piece_complete(sb, identifiant)
        if piece:
            vecteurs.append(_vecteur(piece["embedding"]))
    if not vecteurs:
        return []

    ecartes = set(exclus) | set(ids_contexte)
    proposes = _candidats(sb, _oriente(vecteurs, vecteur_style),
                          emplacement, genre, ecartes, style=nom_style)
    proposes.sort(key=lambda r: r["score"] + bonus_photo(r), reverse=True)

    retenues = []
    for r in proposes[:combien]:
        piece = piece_complete(sb, r["id"])
        if piece:
            retenues.append(_sans_embedding(piece))
    return retenues


def composer_tenues(sb, produit_id=None, *, depart=None, n_tenues=3,
                    emplacements=None, genre=None, styles=None):
    """Plusieurs tenues autour d'une pièce.

    La pièce de départ vient soit du catalogue (produit_id), soit d'une photo
    (depart, construit par piece_de_photo). Renvoie None si le produit demandé
    n'existe pas.
    """
    if depart is None:
        depart = piece_complete(sb, produit_id)
        if depart is None:
            return None

    if genre in GENRES:
        depart = {**depart, "genre": genre}

    tenues = []
    vues_entieres = set()
    deja_vues = set()        # aucune pièce ne réapparaît d'une variante à l'autre
    signatures_vues = set()  # ni aucun équivalent visuel de cette pièce

    for nom_style, vecteur_style in styles_retenus(
            _vecteur(depart["embedding"]), styles, n_tenues):

        pieces = _composer_une(
            sb, depart, nom_style=nom_style, vecteur_style=vecteur_style,
            emplacements=emplacements, deja_vues=deja_vues,
            signatures_vues=signatures_vues,
        )
        if len(pieces) < 2:
            continue

        entiere = tuple(sorted(p["id"] for p in pieces))
        if entiere in vues_entieres:
            continue
        vues_entieres.add(entiere)

        for piece in pieces:
            if piece["id"] == depart["id"]:
                continue
            deja_vues.add(piece["id"])
            signatures_vues.add(signature_piece(
                piece["famille"], _table_sous_familles(sb).get(piece["categorie"]),
                piece["couleur"]))

        tenues.append({
            "style": nom_style,
            "pieces": [_sans_embedding(p) for p in pieces],
            "harmonie": round(
                bonus_couleur_tenue([p.get("couleur") for p in pieces]), 4
            ),
            "total": round(
                sum(float(p["prix"]) for p in pieces if p.get("prix")), 2
            ),
        })

    return tenues
