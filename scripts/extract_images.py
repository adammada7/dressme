"""Extrait les images du parquet vers des fichiers .jpg."""

from pathlib import Path

import pandas as pd

SOURCE = Path("data/polyvore-annotations/data/nondisjoint/validation.parquet")
SORTIE = Path("data/catalogue")
SORTIE.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(SOURCE)
print(f"{len(df)} images à extraire...")

for n, (item_id, image) in enumerate(zip(df["item_id"], df["image"]), 1):
    (SORTIE / f"{item_id}.jpg").write_bytes(image["bytes"])
    if n % 2000 == 0:
        print(f"  {n}/{len(df)}", end="\r")

print(f"\nTerminé : {len(list(SORTIE.glob('*.jpg')))} fichiers.")