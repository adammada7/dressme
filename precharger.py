"""Prépare tout ce qui est lent, pendant la construction de l'image Docker.

    python precharger.py              télécharge le modèle, calcule les vecteurs
    python precharger.py --verifier   recharge le tout, réseau coupé

Le second appel reproduit les conditions du démarrage du conteneur : s'il est
rapide et sans erreur, le démarrage en production le sera aussi.
"""

import os
import sys
import time

MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"
DEPOT = "Marqo/marqo-fashionSigLIP"


def charger(verbeux: bool = True):
    """Exactement ce que fait l'API au démarrage."""
    import open_clip

    from attributs_requete import CACHE_ATTRIBUTS, preparer

    depart = time.monotonic()

    def etape(nom):
        if verbeux:
            print(f"[{time.monotonic() - depart:6.1f}s] {nom}", flush=True)

    etape("modèle")
    model, _, _ = open_clip.create_model_and_transforms(MODELE)
    model.eval()

    etape("tokenizer")
    tokenizer = open_clip.get_tokenizer(MODELE)

    etape("vecteurs d'attributs")
    preparer(model, tokenizer)

    etape(f"terminé (cache : {CACHE_ATTRIBUTS}, "
          f"présent : {CACHE_ATTRIBUTS.exists()})")


def telecharger():
    from huggingface_hub import snapshot_download

    chemin = snapshot_download(DEPOT)
    print(f"dépôt téléchargé dans {chemin}")
    for nom in sorted(os.listdir(chemin)):
        complet = os.path.join(chemin, nom)
        if os.path.isfile(complet):
            print(f"  {os.path.getsize(complet):>12,} o  {nom}")

    charger()
    print("PRECHARGEMENT TERMINE")


if __name__ == "__main__":
    if "--verifier" in sys.argv:
        charger()
        print("RECHARGEMENT HORS LIGNE REUSSI")
    else:
        telecharger()
