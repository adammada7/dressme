"""Recherche dans Supabase à partir d'une image ou d'une phrase."""

import os
import sys
import webbrowser
from pathlib import Path

import open_clip
import torch
from dotenv import load_dotenv
from PIL import Image
from supabase import create_client

MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"
K = 10

if len(sys.argv) < 2:
    sys.exit('Usage : python search_db.py images/1.jpg   ou   python search_db.py "a red dress"')

requete = sys.argv[1]

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_ANON_KEY"])

model, _, preprocess = open_clip.create_model_and_transforms(MODELE)
tokenizer = open_clip.get_tokenizer(MODELE)
model.eval()

if Path(requete).exists():
    entree = preprocess(Image.open(requete).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        v = model.encode_image(entree, normalize=True)
    apercu = f'<img src="{Path(requete).resolve().as_uri()}" height="220">'
else:
    with torch.no_grad():
        v = model.encode_text(tokenizer([requete]), normalize=True)
    apercu = f"<p style='font-size:28px'>&laquo;&nbsp;{requete}&nbsp;&raquo;</p>"

reponse = sb.rpc("chercher_produits", {"requete": v[0].tolist(), "n": K}).execute()
resultats = reponse.data

vignettes = "".join(
    '<figure style="display:inline-block;margin:6px;text-align:center;font:12px sans-serif;width:170px">'
    f'<img src="{Path(r["chemin"]).resolve().as_uri()}" height="160"><br>'
    f'<figcaption><b>{r["score"]:.3f}</b> &middot; {r["categorie"]}<br>{r["titre"]}</figcaption>'
    "</figure>"
    for r in resultats
)

Path("resultats.html").write_text(
    f"<body style='font-family:sans-serif'><h2>Requête</h2>{apercu}"
    f"<h2>Les {K} plus proches — via Supabase</h2>{vignettes}</body>",
    encoding="utf-8",
)
webbrowser.open(Path("resultats.html").resolve().as_uri())

for r in resultats:
    print(f'{r["score"]:.3f}  [{r["categorie"]:<12}] {r["titre"]}')