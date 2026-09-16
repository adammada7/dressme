"""Complète l'envoi : repère ce qui manque et le renvoie avec réessais."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])
BUCKET = "catalogue"

# 1. Inventaire de ce qui est déjà en ligne
presents, page = set(), 0
while True:
    lot = sb.storage.from_(BUCKET).list("", {"limit": 1000, "offset": page * 1000})
    if not lot:
        break
    presents.update(f["name"] for f in lot)
    page += 1
    print(f"  {len(presents)} fichiers en ligne", end="\r")

# 2. Ce qui manque
etiquettes = json.loads(Path("index/etiquettes.json").read_text(encoding="utf-8"))
manquants = [
    Path(e["chemin"]) for e in etiquettes
    if Path(e["chemin"]).name not in presents
]
print(f"\n{len(manquants)} images manquantes.")

if not manquants:
    raise SystemExit("Rien à faire.")


# 3. Renvoi, trois fils seulement, avec attente croissante
def envoyer(chemin: Path) -> bool:
    for tentative in range(4):
        try:
            sb.storage.from_(BUCKET).upload(
                chemin.name,
                chemin.read_bytes(),
                {"content-type": "image/jpeg", "upsert": "true"},
            )
            return True
        except Exception:
            time.sleep(2 ** tentative)      # 1s, 2s, 4s, 8s
    return False


with ThreadPoolExecutor(max_workers=3) as pool:
    resultats = []
    for n, ok in enumerate(pool.map(envoyer, manquants), 1):
        resultats.append(ok)
        if n % 50 == 0:
            print(f"  {n}/{len(manquants)}", end="\r")

print(f"\nRéussis : {sum(resultats)} / {len(manquants)}")