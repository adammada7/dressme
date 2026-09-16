"""Récupère des produits eBay en volume, les encode et les stocke."""

import base64
import io
import os
import time

import httpx
import open_clip
import torch
from dotenv import load_dotenv
from PIL import Image
from supabase import create_client

load_dotenv()

MARCHE = "EBAY_FR"
PAR_PAGE = 200          # maximum autorisé par appel
PAGES = 3               # 3 × 200 = 600 articles visés par requête
MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"

REQUETES = [
    # Hauts
    "men t-shirt", "men shirt", "men polo", "men hoodie", "men sweatshirt",
    "men knit sweater", "women blouse", "women t-shirt", "women top",
    "women knit sweater", "women cardigan",
    # Bas
    "men jeans", "men chinos", "men shorts", "men trousers",
    "women jeans", "women skirt", "women trousers", "women shorts",
    # Robes et ensembles
    "women dress", "women summer dress", "women jumpsuit",
    # Vestes et manteaux
    "leather jacket", "denim jacket", "bomber jacket", "wool coat",
    "trench coat", "puffer jacket", "blazer",
    # Chaussures
    "men sneakers", "men boots", "men loafers",
    "women sneakers", "women heels", "women boots", "women sandals",
    # Accessoires
    "women handbag", "leather belt", "wool scarf", "baseball cap", "sunglasses",
]


def obtenir_token() -> str:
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
    return reponse.json()["access_token"]


def chercher_ebay(token: str, requete: str, offset: int = 0) -> list:
    reponse = httpx.get(
        "https://api.ebay.com/buy/browse/v1/item_summary/search",
        headers={
            "Authorization": f"Bearer {token}",
            "X-EBAY-C-MARKETPLACE-ID": MARCHE,
        },
        params={
            "q": requete,
            "limit": PAR_PAGE,
            "offset": offset,
            "filter": "buyingOptions:{FIXED_PRICE}",
        },
        timeout=30,
    )
    if reponse.status_code >= 400:
        print(f"  eBay {reponse.status_code} : {reponse.text[:120]}")
        return []
    return reponse.json().get("itemSummaries", [])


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
    token = obtenir_token()
    print("Jeton obtenu.")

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
            articles = chercher_ebay(token, requete, offset=page * PAR_PAGE)
            if not articles:
                break

            lignes = []
            for article in articles:
                item_id = article.get("itemId", "").replace("|", "_")
                url_image = (article.get("image") or {}).get("imageUrl")
                prix = (article.get("price") or {}).get("value")

                identifiant = f"ebay_{item_id}"
                if not item_id or not url_image or identifiant in vus:
                    continue
                vus.add(identifiant)

                try:
                    octets = httpx.get(
                        url_image, timeout=20, follow_redirects=True
                    ).content
                    image = Image.open(io.BytesIO(octets)).convert("RGB")
                    entree = preprocess(image).unsqueeze(0)
                    with torch.no_grad():
                        v = model.encode_image(entree, normalize=True)[0].numpy()
                except Exception:
                    continue

                lignes.append({
                    "id": identifiant,
                    "titre": (article.get("title") or "")[:200],
                    "categorie": requete,
                    "marque": None,
                    "prix": float(prix) if prix else None,
                    "devise": (article.get("price") or {}).get("currency"),
                    "url_achat": article.get("itemWebUrl"),
                    "url_image": url_image,
                    "source": "ebay",
                    "embedding": v.tolist(),
                })
                print(f"    page {page + 1} : {len(lignes)} nouveaux", end="\r")

            if lignes and enregistrer(sb, lignes):
                total += len(lignes)
                minutes = (time.time() - depart) / 60
                print(f"    page {page + 1} : +{len(lignes)}"
                      f"  (total {total}, {minutes:.0f} min)")

    print(f"\nTerminé : {total} nouveaux produits.")


if __name__ == "__main__":
    main()