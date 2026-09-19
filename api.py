"""API de recherche visuelle DressMe."""

import hashlib
import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import open_clip
import torch
from dotenv import load_dotenv
from fastapi import (
    BackgroundTasks, FastAPI, File, HTTPException, Query, Request, Response, UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from supabase import create_client

from attributs_requete import attributs_de_la_requete, preparer, reclasser
from tenues import composer_tenues

# ---------------------------------------------------------------- réglages

MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"
CATALOGUE = Path("data/catalogue")
FACTEUR_CANDIDATS = 5

JETON_EBAY = os.environ.get("EBAY_VERIFICATION_TOKEN", "")
URL_EBAY = os.environ.get("EBAY_ENDPOINT_URL", "")

EBAY_CAMPID = os.environ.get("EBAY_CAMPID", "")
EBAY_MKRID = os.environ.get("EBAY_MKRID", "709-53476-19255-0")
EBAY_SITEID = os.environ.get("EBAY_SITEID", "71")

ORIGINES_AUTORISEES = [
    "https://dressme-production-58cd.up.railway.app",
    "http://localhost:8000",
]

ressources = {}


# ------------------------------------------------------------ cycle de vie

@asynccontextmanager
async def cycle_de_vie(app: FastAPI):
    """Charge le modèle une seule fois, au démarrage du serveur."""
    load_dotenv()
    depart = time.monotonic()

    def etape(nom):
        print(f"[démarrage {time.monotonic() - depart:6.1f}s] {nom}", flush=True)

    etape("chargement du modèle")
    model, _, preprocess = open_clip.create_model_and_transforms(MODELE)
    model.eval()

    etape("chargement du tokenizer")
    tokenizer = open_clip.get_tokenizer(MODELE)

    etape("préparation des vecteurs d'attributs")
    ressources["model"] = model
    ressources["preprocess"] = preprocess
    ressources["tokenizer"] = tokenizer
    ressources["attributs"] = preparer(model, tokenizer)

    etape("connexion à Supabase")
    manquantes = [c for c in ("SUPABASE_URL", "SUPABASE_ANON_KEY")
                  if not os.environ.get(c)]
    if manquantes:
        raise RuntimeError(f"variables d'environnement absentes : {manquantes}")
    ressources["sb"] = create_client(
        os.environ["SUPABASE_URL"], os.environ["SUPABASE_ANON_KEY"]
    )

    etape("Prêt.")
    yield
    ressources.clear()


app = FastAPI(title="DressMe API", version="0.5", lifespan=cycle_de_vie)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINES_AUTORISEES,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- fonctions

def journaliser(table: str, donnees: dict):
    """Écrit une ligne de mesure. Ne doit jamais faire échouer une requête."""
    try:
        ressources["sb"].table(table).insert(donnees).execute()
    except Exception as erreur:
        print(f"journalisation {table} échouée :", str(erreur)[:120])


def lien_affilie(url, source: str, origine: str):
    """Reconstruit un lien eBay avec les paramètres de suivi EPN."""
    if not url or source != "ebay" or not EBAY_CAMPID:
        return url

    morceaux = urlsplit(url)
    base = f"{morceaux.scheme}://{morceaux.netloc}{morceaux.path}"
    suivi = {
        "mkcid": "1",
        "mkrid": EBAY_MKRID,
        "siteid": EBAY_SITEID,
        "campid": EBAY_CAMPID,
        "customid": origine,
        "toolid": "10001",
        "mkevt": "1",
    }
    return f"{base}?{urlencode(suivi)}"


def formater(r: dict, origine: str) -> dict:
    """Met une ligne de produit en forme pour le client."""
    return {
        "id": r["id"],
        "titre": r.get("titre"),
        "categorie": r.get("categorie"),
        "famille": r.get("famille"),
        "couleur": r.get("couleur") or r.get("couleur_img"),
        "score": round(r["score"], 4) if r.get("score") is not None else None,
        "image": r.get("url_image") or f"/image/{r['id']}",
        "prix": r.get("prix"),
        "devise": r.get("devise"),
        "url_achat": lien_affilie(r.get("url_achat"), r.get("source"), origine),
        "source": r.get("source"),
    }


def chercher(vecteur, n: int, origine: str = "web"):
    """Recherche vectorielle, puis reclassement selon les attributs devinés."""
    brut = (
        ressources["sb"]
        .rpc("chercher_produits", {
            "requete": vecteur.tolist(),
            "n": n * FACTEUR_CANDIDATS,
            "achetables_seulement": True,
        })
        .execute()
    ).data

    attendus = attributs_de_la_requete(vecteur.numpy(), ressources["attributs"])
    retenus = reclasser(brut, attendus, n)
    return attendus, [formater(r, origine) for r in retenus]


# ------------------------------------------------------------------- routes

@app.get("/health")
def sante():
    return {"statut": "ok"}


@app.get("/search/text")
def recherche_texte(
    taches: BackgroundTasks,
    q: str = Query(..., min_length=2),
    n: int = 10,
):
    with torch.no_grad():
        v = ressources["model"].encode_text(
            ressources["tokenizer"]([q]), normalize=True
        )
    attendus, resultats = chercher(v[0], n, origine="texte")
    taches.add_task(journaliser, "recherches", {
        "type": "texte", "requete": q[:200], "nb_resultats": len(resultats),
    })
    return {"requete": q, "attributs": attendus, "resultats": resultats}


@app.post("/search/image")
async def recherche_image(
    taches: BackgroundTasks,
    fichier: UploadFile = File(...),
    n: int = 10,
):
    try:
        image = Image.open(io.BytesIO(await fichier.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Fichier image illisible")

    entree = ressources["preprocess"](image).unsqueeze(0)
    with torch.no_grad():
        v = ressources["model"].encode_image(entree, normalize=True)

    attendus, resultats = chercher(v[0], n, origine="photo")
    taches.add_task(journaliser, "recherches", {
        "type": "photo", "requete": None, "nb_resultats": len(resultats),
    })
    return {"requete": fichier.filename, "attributs": attendus, "resultats": resultats}


@app.get("/outfit/{produit_id}")
def tenues_autour(produit_id: str, taches: BackgroundTasks, n: int = 3):
    """Compose des tenues autour d'une pièce du catalogue."""
    brutes = composer_tenues(ressources["sb"], produit_id, n_tenues=n)
    if brutes is None:
        raise HTTPException(404, "Pièce introuvable")

    tenues = [
        {
            "harmonie": t["harmonie"],
            "total": t["total"],
            "pieces": [formater(p, "tenue") for p in t["pieces"]],
        }
        for t in brutes
    ]
    taches.add_task(journaliser, "recherches", {
        "type": "tenue", "requete": produit_id[:200], "nb_resultats": len(tenues),
    })
    return {"depart": produit_id, "tenues": tenues}


@app.post("/clic")
async def enregistrer_clic(request: Request, taches: BackgroundTasks):
    """Signale qu'un utilisateur a cliqué sur un lien d'achat."""
    try:
        donnees = await request.json()
    except Exception:
        return Response(status_code=204)

    taches.add_task(journaliser, "clics", {
        "produit_id": str(donnees.get("produit_id") or "")[:200],
        "position": int(donnees.get("position") or 0),
    })
    return Response(status_code=204)


@app.get("/image/{item_id}")
def image_produit(item_id: str):
    if not item_id.isalnum():
        raise HTTPException(400, "Identifiant invalide")
    chemin = CATALOGUE / f"{item_id}.jpg"
    if not chemin.is_file():
        raise HTTPException(404, "Image introuvable")
    return FileResponse(chemin, media_type="image/jpeg")


# --------------------------------------------------- conformité eBay (RGPD)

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


# -------------------------------------------------------------------- pages

@app.get("/a-propos")
def page_a_propos():
    return FileResponse("web/a-propos.html", media_type="text/html")


@app.get("/")
def page_accueil():
    return FileResponse("web/index.html", media_type="text/html")