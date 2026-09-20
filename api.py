"""API de recherche visuelle DressMe."""

import hashlib
import io
import os
import time
import traceback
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
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from supabase import create_client

from attributs_requete import attributs_de_la_requete, preparer, reclasser
from tenues import (
    EMPLACEMENTS, alternatives, avec_qualite_photo, bien_photographies,
    composer_tenues, piece_de_photo,
)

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


@app.exception_handler(Exception)
async def toute_erreur(request: Request, erreur: Exception):
    """Renvoie la cause au client au lieu d'un 500 muet.

    Sans ça, la seule trace est dans le terminal du serveur — inaccessible
    quand l'application tourne sur Railway et qu'on teste depuis un
    téléphone. Le message est court et ne révèle ni chemin ni requête SQL.
    """
    trace = traceback.format_exc()
    print(f"\n--- ERREUR sur {request.method} {request.url.path}\n{trace}",
          flush=True)

    derniere = trace.strip().splitlines()[-1] if trace else str(erreur)
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(erreur).__name__}: {str(erreur)[:200]}",
                 "ou": request.url.path,
                 "derniere_ligne": derniere[:200]},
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
    ).data or []

    # Même exigence que pour les tenues : une annonce photographiée sur un
    # parquet ne remonte pas si des packshots répondent aussi bien.
    brut = bien_photographies(avec_qualite_photo(ressources["sb"], brut))

    attendus = attributs_de_la_requete(vecteur.numpy(), ressources["attributs"])
    retenus = reclasser(brut, attendus, n)
    return attendus, [formater(r, origine) for r in retenus]


def emplacements_demandes(texte):
    """"bas,chaussures" -> {"bas", "chaussures"}. None si rien n'est demandé."""
    if not texte:
        return None
    voulus = {m.strip().lower() for m in texte.split(",") if m.strip()}
    inconnus = voulus - set(EMPLACEMENTS)
    if inconnus:
        raise HTTPException(
            400, f"emplacements inconnus : {sorted(inconnus)} "
                 f"(attendus parmi {list(EMPLACEMENTS)})")
    return voulus or None


def rendre_tenues(brutes: list) -> list:
    return [
        {
            "style": t.get("style"),
            "harmonie": t["harmonie"],
            "total": t["total"],
            "pieces": [formater(p, "tenue") for p in t["pieces"]],
        }
        for t in brutes
    ]


def vecteur_du_style(nom):
    """Le vecteur d'un style nommé, ou None si le nom est vide ou inconnu."""
    styles = ressources["attributs"].get("style")
    if not nom or not styles:
        return None
    noms, matrice = styles
    return matrice[noms.index(nom)] if nom in noms else None


def liste_identifiants(texte: str) -> list:
    return [m.strip() for m in (texte or "").split(",") if m.strip()]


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


@app.get("/outfit/alternatives")
def autres_pieces(
    emplacement: str,
    pieces: str,
    exclus: str = "",
    style: str = None,
    genre: str = None,
    n: int = 6,
):
    """D'autres choix pour un seul emplacement, le reste de la tenue inchangé.

    Le contexte est l'ensemble des pièces conservées : on cherche autour de
    leur centre, incliné vers le même style, en écartant ce qui a déjà été vu.
    """
    if emplacement not in EMPLACEMENTS:
        raise HTTPException(
            400, f"emplacement inconnu : {emplacement} "
                 f"(attendu parmi {list(EMPLACEMENTS)})")

    contexte = liste_identifiants(pieces)
    if not contexte:
        raise HTTPException(400, "il faut au moins une pièce de contexte")

    trouvees = alternatives(
        ressources["sb"], emplacement, contexte,
        exclus=liste_identifiants(exclus),
        nom_style=style,
        vecteur_style=vecteur_du_style(style),
        genre=genre or "unisexe",
        combien=min(n, 12),
    )
    return {
        "emplacement": emplacement,
        "pieces": [formater(p, "alternative") for p in trouvees],
    }


@app.get("/outfit/{produit_id}")
def tenues_autour(
    produit_id: str,
    taches: BackgroundTasks,
    n: int = 3,
    emplacements: str = None,
    genre: str = None,
):
    """Compose des tenues autour d'une pièce du catalogue."""
    brutes = composer_tenues(
        ressources["sb"], produit_id, n_tenues=n,
        emplacements=emplacements_demandes(emplacements), genre=genre,
        styles=ressources["attributs"].get("style"),
    )
    if brutes is None:
        raise HTTPException(404, "Pièce introuvable")

    tenues = rendre_tenues(brutes)
    taches.add_task(journaliser, "recherches", {
        "type": "tenue", "requete": produit_id[:200], "nb_resultats": len(tenues),
    })
    return {"depart": produit_id, "tenues": tenues}


@app.post("/outfit/image")
async def tenues_depuis_photo(
    taches: BackgroundTasks,
    fichier: UploadFile = File(...),
    n: int = 3,
    emplacements: str = None,
    genre: str = None,
    famille: str = None,
):
    """Compose des tenues autour d'une pièce photographiée par l'utilisateur.

    La pièce de départ n'existe pas en base : son vecteur vient de l'image, sa
    famille et sa couleur des prédicteurs déjà en place. Le genre ne peut pas
    se lire sur une photo — il vient du réglage de l'utilisateur.
    """
    voulus = emplacements_demandes(emplacements)

    try:
        image = Image.open(io.BytesIO(await fichier.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "Fichier image illisible")

    entree = ressources["preprocess"](image).unsqueeze(0)
    with torch.no_grad():
        v = ressources["model"].encode_image(entree, normalize=True)

    if famille and famille not in EMPLACEMENTS:
        raise HTTPException(
            400, f"famille inconnue : {famille} (attendue parmi {list(EMPLACEMENTS)})")

    attendus = attributs_de_la_requete(v[0].numpy(), ressources["attributs"])
    # La famille corrigée par l'utilisateur prime sur celle devinée par le
    # modèle : il regarde la photo, nous non.
    retenue = famille or attendus.get("famille")

    depart = piece_de_photo(
        v[0].numpy(),
        famille=retenue,
        couleur=attendus.get("couleur"),
        genre=genre or "unisexe",
    )

    brutes = composer_tenues(
        ressources["sb"], depart=depart, n_tenues=n, emplacements=voulus,
        styles=ressources["attributs"].get("style"),
    )
    tenues = rendre_tenues(brutes)

    taches.add_task(journaliser, "recherches", {
        "type": "tenue_photo", "requete": retenue, "nb_resultats": len(tenues),
    })
    return {
        "depart": "photo",
        "attributs": attendus,
        "famille_retenue": retenue,
        "famille_corrigee": bool(famille),
        "tenues": tenues,
    }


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