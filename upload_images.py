"""Dépose les images du catalogue sur Supabase Storage."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

BUCKET = "catalogue"
etiquettes = json.loads(Path("index/etiquettes.json").read_text(encoding="utf-8"))
chemins = [Path(e["chemin"]) for e in etiquettes]
print(f"{len(chemins)} images à envoyer...")

echecs = []


def envoyer(chemin: Path) -> bool:
    try:
        sb.storage.from_(BUCKET).upload(
            chemin.name,
            chemin.read_bytes(),
            {"content-type": "image/jpeg", "upsert": "true"},
        )
        return True
    except Exception as erreur:
        echecs.append((chemin.name, str(erreur)[:80]))
        return False


with ThreadPoolExecutor(max_workers=8) as pool:
    for n, _ in enumerate(pool.map(envoyer, chemins), 1):
        if n % 100 == 0:
            print(f"  {n}/{len(chemins)}", end="\r")

print(f"\nTerminé. {len(echecs)} échecs.")
for nom, erreur in echecs[:10]:
    print(f"  {nom} : {erreur}")