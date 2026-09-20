"""Récupère des produits eBay en volume, les encode et les stocke."""

import base64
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

MARCHE = "EBAY_FR"
PAR_PAGE = 200
PAGES = 3
LOT_ENCODAGE = 32
FILS_TELECHARGEMENT = 8
MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"

REQUETES = [
    "men t-shirt", "men shirt", "men polo", "men hoodie", "men sweatshirt",
    "men knit sweater", "women blouse", "women t-shirt", "women top",
    "women knit sweater", "women cardigan",
    "men jeans", "men chinos", "men shorts", "men trousers",
    "women jeans", "women skirt", "women trousers", "women shorts",
    "women dress", "women summer dress", "women jumpsuit",
    "leather jacket", "denim jacket", "bomber jacket", "wool coat",
    "trench coat", "puffer jacket", "blazer",
    "men sneakers", "men boots", "men loafers",
    "women sneakers", "women heels", "women boots", "women sandals",
    "women handbag", "leather belt", "wool scarf", "baseball cap", "sunglasses",
    # Manquaient complètement au catalogue : aucun jogging n'avait jamais pu
    # être proposé dans une tenue, faute d'en avoir ingéré un seul.
    "men joggers", "men sweatpants", "men track pants", "men cargo pants",
    "women joggers", "women sweatpants", "overshirt",
]

# États eBay retenus. 1000 neuf avec étiquette, 1500 neuf sans étiquette,
# 1750 neuf avec défauts, 2000/2500 reconditionné, 4000 très bon état.
# L'occasion ordinaire (3000) est écartée : c'est elle qui apporte les
# photos sur parquet. Le script sonde ce filtre au démarrage et prévient
# s'il vide le catalogue — certaines catégories de vêtements n'emploient
# que 1000, 1500 et 3000.
ETATS = ["1000", "1500", "1750", "2000", "2500", "4000"]
FILTRE = ("buyingOptions:{FIXED_PRICE},"
          "conditionIds:{" + "|".join(ETATS) + "}")


class Jeton:
    """Garde le jeton eBay et le renouvelle avant qu'il n'expire."""

    def __init__(self):
        self.valeur = None
        self.expire_a = 0.0

    def obtenir(self, forcer: bool = False) -> str:
        if self.valeur and not forcer and time.time() < self.expire_a - 120:
            return self.valeur

        identifiants = base64.b64encode(
            f"{os.environ['EBAY_APP_ID']}:{os.environ['EBAY_CERT_ID']}".encode()
        ).decode()
        reponse = httpx.post(
            "https://api.ebay.com/identity/v1/oauth2/token",
            headers={
                "Authorization": f"Basic {identifiants}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
            data={
                "grant_type": "client_credentials",
                "scope": "https://api.ebay.com/oauth/api_scope",
            },
            timeout=30,
        )
        reponse.raise_for_status()
        donnees = reponse.json()
        self.valeur = donnees["access_token"]
        self.expire_a = time.time() + donnees.get("expires_in", 7200)
        print("  (jeton renouvelé)")
        return self.valeur


def chercher_ebay(jeton: Jeton, requete: str, offset: int = 0,
                  filtre: str = FILTRE) -> list:
    for essai in range(2):
        reponse = httpx.get(
            "https://api.ebay.com/buy/browse/v1/item_summary/search",
            headers={
                "Authorization": f"Bearer {jeton.obtenir(forcer=essai > 0)}",
                "X-EBAY-C-MARKETPLACE-ID": MARCHE,
            },
            params={
                "q": requete,
                "limit": PAR_PAGE,
                "offset": offset,
                "filter": filtre,
            },
            timeout=30,
        )
        if reponse.status_code == 401:
            continue                      # jeton expiré : on le force et on réessaie
        if reponse.status_code >= 400:
            print(f"  eBay {reponse.status_code} : {reponse.text[:100]}")
            return []
        return reponse.json().get("itemSummaries", [])
    print("  eBay 401 persistant.")
    return []


def qualite_photo(image):
    """Même mesure que calculer_packshot.py : part de pourtour clair et uni.

    L'image est déjà en mémoire pour l'encodage — autant la noter ici plutôt
    que de la retélécharger dans un second script.
    """
    petite = image.copy()
    petite.thumbnail((160, 160))
    tableau = np.asarray(petite, dtype=np.int16)
    if tableau.ndim != 3 or min(tableau.shape[:2]) < 8:
        return None, None

    hauteur, largeur, _ = tableau.shape
    marge_h = max(1, int(hauteur * 0.07))
    marge_l = max(1, int(largeur * 0.07))
    bordure = np.concatenate([
        tableau[:marge_h, :, :].reshape(-1, 3),
        tableau[-marge_h:, :, :].reshape(-1, 3),
        tableau[:, :marge_l, :].reshape(-1, 3),
        tableau[:, -marge_l:, :].reshape(-1, 3),
    ])

    clair = float(np.mean(np.all(bordure > 232, axis=1)))
    ecart = np.abs(bordure - np.median(bordure, axis=0)).max(axis=1)
    return round(clair, 4), round(float(np.mean(ecart < 18)), 4)


def sonder_filtre(jeton: Jeton, requete: str = "men jeans") -> None:
    """Compare une recherche filtrée et non filtrée, et prévient si ça vide.

    Les états eBay ne sont pas les mêmes selon les catégories. Plutôt que de
    supposer que notre filtre est valable pour le vêtement, on le vérifie.
    """
    sans = len(chercher_ebay(jeton, requete,
                             filtre="buyingOptions:{FIXED_PRICE}"))
    avec = len(chercher_ebay(jeton, requete))
    print(f"Sondage du filtre d'état sur « {requete} » : "
          f"{avec} résultats filtrés contre {sans} sans filtre")
    if sans and avec < sans * 0.15:
        print("  ATTENTION : le filtre écarte plus de 85 % des annonces.")
        print("  Le vêtement n'emploie probablement que les états 1000, 1500")
        print("  et 3000. Ajoute \"3000\" à ETATS si le catalogue reste maigre.")
    print()


def telecharger(article):
    """Télécharge une image. Renvoie (article, image) ou (article, None)."""
    url = (article.get("image") or {}).get("imageUrl")
    try:
        octets = httpx.get(url, timeout=20, follow_redirects=True).content
        return article, Image.open(io.BytesIO(octets)).convert("RGB")
    except Exception:
        return article, None


def ids_deja_presents(sb) -> set:
    presents, debut = set(), 0
    while True:
        lot = (
            sb.table("produits")
            .select("id")
            .eq("source", "ebay")
            .range(debut, debut + 999)
            .execute()
        ).data
        if not lot:
            break
        presents.update(ligne["id"] for ligne in lot)
        debut += 1000
        print(f"  inventaire : {len(presents)}", end="\r")
    return presents


def enregistrer_qualite(sb, articles) -> None:
    """Range les scores de photo dans attributs, en même temps que l'ingestion.

    Sans ça, il faudrait relancer calculer_packshot.py après chaque
    ingestion — et les nouveaux produits resteraient invisibles au filtre
    de qualité jusque-là.
    """
    lignes = [
        {"id": a["_id"], "fond_clair": a["_photo"][0], "fond_uni": a["_photo"][1]}
        for a in articles
        if a.get("_photo") and a["_photo"][0] is not None
    ]
    if not lignes:
        return
    for debut in range(0, len(lignes), 100):
        for essai in range(3):
            try:
                sb.table("attributs").upsert(lignes[debut:debut + 100]).execute()
                break
            except Exception as erreur:
                print(f"    qualité non écrite ({str(erreur)[:40]})")
                time.sleep(2 ** essai)


def enregistrer(sb, lignes, taille=25) -> bool:
    for debut in range(0, len(lignes), taille):
        morceau = lignes[debut:debut + taille]
        for essai in range(4):
            try:
                sb.table("produits").upsert(morceau).execute()
                break
            except Exception as erreur:
                print(f"  échec ({str(erreur)[:50]}), tentative {essai + 2}/4")
                time.sleep(2 ** essai)
        else:
            return False
    return True


def main():
    jeton = Jeton()
    jeton.obtenir()
    sonder_filtre(jeton)

    print("Chargement du modèle...")
    model, _, preprocess = open_clip.create_model_and_transforms(MODELE)
    model.eval()

    sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

    vus = ids_deja_presents(sb)
    print(f"\n{len(vus)} produits eBay déjà en base.")
    total, depart = 0, time.time()

    for n_req, requete in enumerate(REQUETES, 1):
        print(f"\n[{n_req}/{len(REQUETES)}] « {requete} »")

        for page in range(PAGES):
            articles = chercher_ebay(jeton, requete, offset=page * PAR_PAGE)
            if not articles:
                break

            # 1. Ne garder que les nouveautés
            nouveaux = []
            for article in articles:
                item_id = article.get("itemId", "").replace("|", "_")
                identifiant = f"ebay_{item_id}"
                if (
                    not item_id
                    or not (article.get("image") or {}).get("imageUrl")
                    or identifiant in vus
                ):
                    continue
                vus.add(identifiant)
                article["_id"] = identifiant
                nouveaux.append(article)

            if not nouveaux:
                print(f"    page {page + 1} : rien de nouveau")
                continue

            # 2. Télécharger en parallèle
            with ThreadPoolExecutor(max_workers=FILS_TELECHARGEMENT) as pool:
                telecharges = [
                    (a, im) for a, im in pool.map(telecharger, nouveaux)
                    if im is not None
                ]

            # 3. Encoder par lots
            lignes = []
            for debut in range(0, len(telecharges), LOT_ENCODAGE):
                morceau = telecharges[debut:debut + LOT_ENCODAGE]
                try:
                    tenseur = torch.stack([preprocess(im) for _, im in morceau])
                    with torch.no_grad():
                        vecteurs = model.encode_image(tenseur, normalize=True).numpy()
                except Exception as erreur:
                    print(f"    lot ignoré ({erreur})")
                    continue

                for (article, image), v in zip(morceau, vecteurs):
                    prix = (article.get("price") or {}).get("value")
                    article["_photo"] = qualite_photo(image)
                    lignes.append({
                        "id": article["_id"],
                        "titre": (article.get("title") or "")[:200],
                        "categorie": requete,
                        "marque": None,
                        "prix": float(prix) if prix else None,
                        "devise": (article.get("price") or {}).get("currency"),
                        "url_achat": article.get("itemWebUrl"),
                        "url_image": (article.get("image") or {}).get("imageUrl"),
                        "source": "ebay",
                        "embedding": v.tolist(),
                    })

            # 4. Enregistrer
            if lignes and enregistrer(sb, lignes):
                enregistrer_qualite(sb, nouveaux)
                total += len(lignes)
                minutes = (time.time() - depart) / 60
                print(f"    page {page + 1} : +{len(lignes)}"
                      f"  (total {total}, {minutes:.0f} min)")

    print(f"\nTerminé : {total} nouveaux produits.")


if __name__ == "__main__":
    main()