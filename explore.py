"""Affiche quelques tenues du dataset Polyvore en clair."""

import json
import random
from pathlib import Path

BASE = Path("data/polyvore-annotations")

outfits = json.loads((BASE / "nondisjoint" / "train.json").read_text(encoding="utf-8"))
meta = json.loads((BASE / "polyvore_item_metadata.json").read_text(encoding="utf-8"))
titres = json.loads((BASE / "polyvore_outfit_titles.json").read_text(encoding="utf-8"))

print(f"{len(outfits)} tenues, {len(meta)} articles référencés.\n")

for tenue in random.sample(outfits, 5):
    sid = tenue["set_id"]
    titre = titres.get(sid, {}).get("title", "(sans titre)")
    print(f"=== Tenue {sid} — « {titre} » ({len(tenue['items'])} pièces)")
    for item in tenue["items"]:
        m = meta.get(item["item_id"], {})
        categorie = m.get("semantic_category", "?")
        nom = m.get("title") or m.get("url_name", "?")
        print(f"    [{categorie:<12}] {nom}")
    print()