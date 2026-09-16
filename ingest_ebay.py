"""Récupère de vrais produits depuis l'API eBay, les encode et les stocke."""

import base64
import io
import os

import httpx
import numpy as np
import open_clip
import torch
from dotenv import load_dotenv
from PIL import Image
from supabase import create_client

load_dotenv()

MARCHE = "EBAY_FR"          # EBAY_GB, EBAY_DE, EBAY_US... selon le marché visé
PAR_REQUETE = 100           # 200 maximum par appel
MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"

REQUETES = [
    "men shorts", "men jeans", "men t-shirt", "men sneakers", "men jacket",
    "women dress", "women skirt", "women blouse", "women heels", "women handbag",
    "leather jacket", "wool coat", "denim jacket", "hoodie", "knit sweater",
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


def chercher_ebay(token: str, requete: str) -> list:
    reponse = httpx.get(
        "https://api.ebay.com/buy/browse/v1/item_summary/search",
        headers={
            "Authorization": f"Bearer {token}",
            "X-EBAY-C-MARKETPLACE-ID": MARCHE,
        },
        params={
            "q": requete,
            "limit": PAR_REQUETE,
            "filter": "buyingOptions:{FIXED_PRICE}",
        },
        timeout=30,
    )
    reponse.raise_for_status()
    return reponse.json().get("itemSummaries", [])


def main():
    token = obtenir_token()
    print("Jeton obtenu.")

    print("Chargement du modèle...")
    model, _, preprocess = open_clip.create_model_and_transforms(MODELE)
    model.eval()

    sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

    vus = set()
    total = 0

    for requete in REQUETES:
        articles = chercher_ebay(token, requete)
        print(f"\n« {requete} » : {len(articles)} articles")

        lignes = []
        for article in articles:
            item_id = article.get("itemId", "").replace("|", "_")
            url_image = (article.get("image") or {}).get("imageUrl")
            prix = (article.get("price") or {}).get("value")

            if not item_id or not url_image or item_id in vus:
                continue
            vus.add(item_id)

            try:
                octets = httpx.get(url_image, timeout=20, follow_redirects=True).content
                image = Image.open(io.BytesIO(octets)).convert("RGB")
                entree = preprocess(image).unsqueeze(0)
                with torch.no_grad():
                    v = model.encode_image(entree, normalize=True)[0].numpy()
            except Exception as erreur:
                print(f"  image ignorée ({erreur})")
                continue

            lignes.append({
                "id": f"ebay_{item_id}",
                "titre": (article.get("title") or "")[:200],
                "categorie": requete,
                "marque": article.get("seller", {}).get("username"),
                "prix": float(prix) if prix else None,
                "devise": (article.get("price") or {}).get("currency"),
                "url_achat": article.get("itemWebUrl"),
                "url_image": url_image,
                "source": "ebay",
                "embedding": v.tolist(),
            })
            print(f"  {len(lignes)}/{len(articles)}", end="\r")

        if lignes:
            sb.table("produits").upsert(lignes).execute()
            total += len(lignes)
            print(f"  {len(lignes)} produits enregistrés.")

    print(f"\nTerminé : {total} produits réels ajoutés.")


if __name__ == "__main__":
    main()