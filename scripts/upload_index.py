"""Envoie l'index vectoriel local vers Supabase."""

import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

vecteurs = np.load("index/vecteurs.npy")
etiquettes = json.loads(Path("index/etiquettes.json").read_text(encoding="utf-8"))
assert len(vecteurs) == len(etiquettes), "index incohérent"

LOT = 500
print(f"{len(etiquettes)} produits à envoyer...")

for debut in range(0, len(etiquettes), LOT):
    lignes = [
        {
            "id": e["id"],
            "titre": e["titre"],
            "categorie": e["categorie"],
            "chemin": e["chemin"],
            "embedding": vecteurs[i].tolist(),
        }
        for i, e in enumerate(etiquettes[debut:debut + LOT], start=debut)
    ]
    sb.table("produits").upsert(lignes).execute()
    print(f"  {min(debut + LOT, len(etiquettes))}/{len(etiquettes)}", end="\r")

print("\nTerminé.")