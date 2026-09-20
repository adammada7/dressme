"""Planche de contact pour vérifier que le score correspond à ton œil.

    python apercu_packshot.py

Écrit apercu_packshot.html : une ligne par tranche de score, avec de vraies
photos du catalogue. Une mesure qu'on n'a pas regardée ne vaut rien — et
celle-ci prétend juger « joli », donc c'est toi qui valides.
"""

import os
import webbrowser
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

PAR_TRANCHE = 12
TRANCHES = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 0.85), (0.85, 1.01)]
SORTIE = Path("apercu_packshot.html")

morceaux = ["""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<title>Score de packshot</title><style>
body{font:15px system-ui;margin:24px;background:#111;color:#eee}
h2{font-size:15px;margin:26px 0 8px;font-weight:650}
.bande{display:flex;gap:8px;flex-wrap:wrap}
figure{margin:0;width:120px}
img{width:120px;height:120px;object-fit:contain;background:#fff;border-radius:8px}
figcaption{font-size:10px;color:#999;margin-top:3px}
</style></head><body>
<h1>Score de packshot</h1>
<p>De haut en bas : photos d'ambiance vers packshots studio.
Si l'ordre ne correspond pas à ce que tu trouves joli, la mesure est à revoir.</p>
"""]

for bas, haut in TRANCHES:
    lignes = (sb.table("attributs")
              .select("id, fond_clair, fond_uni, produits(titre, url_image, categorie)")
              .gte("fond_clair", bas).lt("fond_clair", haut)
              .limit(PAR_TRANCHE).execute()).data or []

    morceaux.append(f"<h2>fond_clair entre {bas} et {haut} "
                    f"— {len(lignes)} exemples</h2><div class='bande'>")
    for ligne in lignes:
        produit = ligne.get("produits") or {}
        if isinstance(produit, list):
            produit = produit[0] if produit else {}
        url = produit.get("url_image")
        if not url:
            continue
        morceaux.append(
            f"<figure><img src='{url}' loading='lazy' alt=''>"
            f"<figcaption>{ligne['fond_clair']:.2f} / {ligne['fond_uni']:.2f}<br>"
            f"{(produit.get('categorie') or '')}</figcaption></figure>")
    morceaux.append("</div>")

morceaux.append("</body></html>")
SORTIE.write_text("".join(morceaux), encoding="utf-8")
print(f"Écrit {SORTIE.resolve()}")
webbrowser.open(SORTIE.resolve().as_uri())
