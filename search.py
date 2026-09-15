"""Recherche les vêtements les plus proches d'une image ou d'une phrase."""

import json
import sys
import webbrowser
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

MODELE = "hf-hub:Marqo/marqo-fashionSigLIP"
K = 10

if len(sys.argv) < 2:
    sys.exit('Usage : python search.py images/1.jpg   ou   python search.py "a red summer dress"')

requete = sys.argv[1]

vecteurs = np.load("index/vecteurs.npy")
etiquettes = json.loads(Path("index/etiquettes.json").read_text(encoding="utf-8"))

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

scores = (v.numpy() @ vecteurs.T)[0]
meilleurs = np.argsort(-scores)[:K]

vignettes = "".join(
    '<figure style="display:inline-block;margin:6px;text-align:center;font:12px sans-serif;width:170px">'
    f'<img src="{Path(etiquettes[i]["chemin"]).resolve().as_uri()}" height="160"><br>'
    f'<figcaption><b>{scores[i]:.3f}</b> &middot; {etiquettes[i]["categorie"]}<br>'
    f'{etiquettes[i]["titre"]}</figcaption>'
    "</figure>"
    for i in meilleurs
)

Path("resultats.html").write_text(
    f"<body style='font-family:sans-serif'><h2>Requête</h2>{apercu}"
    f"<h2>Les {K} plus proches</h2>{vignettes}</body>",
    encoding="utf-8",
)
webbrowser.open(Path("resultats.html").resolve().as_uri())

for i in meilleurs:
    print(f'{scores[i]:.3f}  [{etiquettes[i]["categorie"]:<12}] {etiquettes[i]["titre"]}')