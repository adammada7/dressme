"""Note la qualité de chaque photo produit, sans modèle.

Un packshot de boutique se reconnaît à son pourtour : uniforme, souvent
blanc. Une annonce d'occasion photographiée sur un parquet a un pourtour
bruité et sombre. C'est mesurable directement sur les pixels — aucun
jugement, aucun réseau de neurones, donc aucune évaluation circulaire.

    python calculer_packshot.py

Reprenable : les produits déjà notés sont sautés.
"""

import io
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
from dotenv import load_dotenv
from PIL import Image
from supabase import create_client

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

PAGE = 400            # produits lus par tour
PARALLELE = 16        # téléchargements simultanés
LARGEUR = 160         # on réduit : la mesure ne demande pas de détail
BANDE = 0.07          # épaisseur du pourtour examiné, en part de l'image
SEUIL_CLAIR = 232     # au-dessus, on considère le pixel comme blanc
TOLERANCE_UNI = 18    # écart admis à la médiane du pourtour


def pourtour(tableau: np.ndarray) -> np.ndarray:
    """Les pixels du cadre extérieur, mis bout à bout."""
    hauteur, largeur, _ = tableau.shape
    marge_h = max(1, int(hauteur * BANDE))
    marge_l = max(1, int(largeur * BANDE))
    return np.concatenate([
        tableau[:marge_h, :, :].reshape(-1, 3),
        tableau[-marge_h:, :, :].reshape(-1, 3),
        tableau[:, :marge_l, :].reshape(-1, 3),
        tableau[:, -marge_l:, :].reshape(-1, 3),
    ])


def noter(octets: bytes):
    """(part de pourtour blanc, part de pourtour uniforme), ou None."""
    try:
        image = Image.open(io.BytesIO(octets)).convert("RGB")
    except Exception:
        return None

    image.thumbnail((LARGEUR, LARGEUR))
    tableau = np.asarray(image, dtype=np.int16)
    if tableau.ndim != 3 or min(tableau.shape[:2]) < 8:
        return None

    bordure = pourtour(tableau)
    clair = float(np.mean(np.all(bordure > SEUIL_CLAIR, axis=1)))

    mediane = np.median(bordure, axis=0)
    ecart = np.abs(bordure - mediane).max(axis=1)
    uni = float(np.mean(ecart < TOLERANCE_UNI))

    return round(clair, 4), round(uni, 4)


def telecharger(client, produit):
    try:
        reponse = client.get(produit["url_image"], timeout=20)
        reponse.raise_for_status()
        return produit["id"], reponse.content
    except Exception:
        return produit["id"], None


def enregistrer(lignes):
    for debut in range(0, len(lignes), 200):
        tranche = lignes[debut:debut + 200]
        for essai in range(4):
            try:
                sb.table("attributs").upsert(tranche).execute()
                break
            except Exception as erreur:
                print(f"    échec écriture ({str(erreur)[:50]}), nouvel essai")
                time.sleep(2 ** essai)


def deja_notes() -> set:
    """Les identifiants déjà mesurés, pour pouvoir reprendre."""
    connus, debut = set(), 0
    while True:
        lot = (sb.table("attributs").select("id")
               .not_.is_("fond_clair", "null")
               .range(debut, debut + 999).execute()).data
        if not lot:
            return connus
        connus.update(l["id"] for l in lot)
        debut += 1000


print("Lecture des produits déjà notés...")
connus = deja_notes()
print(f"  {len(connus)} déjà mesurés\n")

debut, traites, ignores = 0, 0, 0
distribution = Counter()
depart = time.time()

with httpx.Client(follow_redirects=True) as client:
    while True:
        lot = (sb.table("produits")
               .select("id, url_image")
               .eq("source", "ebay")
               .not_.is_("url_image", "null")
               .range(debut, debut + PAGE - 1).execute()).data
        if not lot:
            break
        debut += PAGE

        a_faire = [p for p in lot if p["id"] not in connus]
        if not a_faire:
            continue

        with ThreadPoolExecutor(max_workers=PARALLELE) as pool:
            images = list(pool.map(lambda p: telecharger(client, p), a_faire))

        lignes = []
        for identifiant, octets in images:
            if not octets:
                ignores += 1
                continue
            note = noter(octets)
            if note is None:
                ignores += 1
                continue
            clair, uni = note
            lignes.append({"id": identifiant, "fond_clair": clair, "fond_uni": uni})
            distribution[round(clair, 1)] += 1

        if lignes:
            enregistrer(lignes)
            traites += len(lignes)

        minutes = (time.time() - depart) / 60
        print(f"  {traites} notés, {ignores} ignorés — {minutes:.0f} min", end="\r")

print(f"\n\nTerminé : {traites} produits notés, {ignores} ignorés.\n")
print("Répartition du fond clair (0 = photo d'ambiance, 1 = packshot) :")
for niveau in sorted(distribution):
    barre = "#" * max(1, distribution[niveau] * 50 // max(distribution.values()))
    print(f"  {niveau:>3.1f}  {distribution[niveau]:>6}  {barre}")
