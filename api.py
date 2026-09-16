"""API de recherche visuelle DressMe."""
from fastapi.staticfiles import StaticFiles
import hashlib
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import open_clip
import torch
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from supabase import create_client

MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"
CATALOGUE = Path("data/catalogue")

ressources = {}


@asynccontextmanager
async def cycle_de_vie(app: FastAPI):
    """Charge le modèle une seule fois, au démarrage du serveur."""
    load_dotenv()
    print("Chargement du modèle...")
    model, _, preprocess = open_clip.create_model_and_transforms(MODELE)
    model.eval()
    ressources["model"] = model
    ressources["preprocess"] = preprocess
    ressources["tokenizer"] = open_clip.get_tokenizer(MODELE)
    ressources["sb"] = create_client(
        os.environ["SUPABASE_URL"], os.environ["SUPABASE_ANON_KEY"]
    )
    print("Prêt.")
    yield
    ressources.clear()


app = FastAPI(title="DressMe API", version="0.1", lifespan=cycle_de_vie)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # à restreindre avant toute mise en ligne publique
    allow_methods=["*"],
    allow_headers=["*"],
)


def chercher(vecteur, n: int):
    reponse = (
        ressources["sb"]
        .rpc("chercher_produits", {"requete": vecteur.tolist(), "n": n})
        .execute()
    )
    return [
        {
            "id": r["id"],
            "titre": r["titre"],
            "categorie": r["categorie"],
            "score": round(r["score"], 4),
            "image": r["url_image"] or f"/image/{r['id']}",
            "prix": r["prix"],
            "devise": r["devise"],
            "url_achat": r["url_achat"],
            "source": r["source"],
        }
        for r in reponse.data
    ]

@app.get("/health")
def sante():
    return {"statut": "ok"}


@app.get("/search/text")
def recherche_texte(q: str = Query(..., min_length=2), n: int = 10):
    with torch.no_grad():
        v = ressources["model"].encode_text(
            ressources["tokenizer"]([q]), normalize=True
        )
    return {"requete": q, "resultats": chercher(v[0], n)}


@app.post("/search/image")
async def recherche_image(fichier: UploadFile = File(...), n: int = 10):
    try:
        image = Image.open(io.BytesIO(await fichier.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Fichier image illisible")

    entree = ressources["preprocess"](image).unsqueeze(0)
    with torch.no_grad():
        v = ressources["model"].encode_image(entree, normalize=True)
    return {"requete": fichier.filename, "resultats": chercher(v[0], n)}


@app.get("/image/{item_id}")
def image_produit(item_id: str):
    if not item_id.isalnum():
        raise HTTPException(400, "Identifiant invalide")
    chemin = CATALOGUE / f"{item_id}.jpg"
    if not chemin.is_file():
        raise HTTPException(404, "Image introuvable")
    return FileResponse(chemin, media_type="image/jpeg")
JETON_EBAY = os.environ.get("EBAY_VERIFICATION_TOKEN", "")
URL_EBAY = os.environ.get("EBAY_ENDPOINT_URL", "")


@app.get("/ebay/deletion")
def ebay_validation(challenge_code: str):
    """eBay vérifie que cet endpoint nous appartient via un défi."""
    empreinte = hashlib.sha256(
        (challenge_code + JETON_EBAY + URL_EBAY).encode("utf-8")
    ).hexdigest()
    return {"challengeResponse": empreinte}


@app.post("/ebay/deletion")
async def ebay_notification(request: Request):
    """Notification de suppression de compte : accuser réception suffit."""
    donnees = await request.json()
    print("Notification eBay :", donnees.get("metadata", {}).get("topic"))
    return Response(status_code=204)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://dressme-production-58cd.up.railway.app/",
        "http://localhost:8000",
    ],
    allow_methods=["*"],
    allow_headers=["*"],)

@app.get("/debug/fichiers")
def debug_fichiers():
    from pathlib import Path
    racine = Path(".").resolve()
    dossier_web = racine / "web"
    return {
        "repertoire_courant": str(racine),
        "racine": sorted(p.name for p in racine.iterdir()),
        "web": sorted(p.name for p in dossier_web.iterdir())
        if dossier_web.is_dir()
        else "dossier absent",
    }

@app.get("/")
def page_accueil():
    return FileResponse("web/index.html", media_type="text/html")


