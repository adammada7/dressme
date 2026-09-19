"""Teste les permissions d'écriture sur recherches et clics.

Reproduit exactement ce que fait l'API, avec la clé anon puis la clé
service_role, pour séparer un problème de GRANT d'un problème de RLS.

    python diagnostic_perms.py
"""

import json
import os
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()

URL = os.environ["SUPABASE_URL"]
ANON = os.environ["SUPABASE_ANON_KEY"]
SERVICE = os.environ.get("SUPABASE_SERVICE_KEY", "")


def appel(cle, methode, chemin, corps=None):
    requete = urllib.request.Request(
        f"{URL}/rest/v1/{chemin}",
        method=methode,
        data=json.dumps(corps).encode() if corps is not None else None,
        headers={
            "apikey": cle,
            "Authorization": f"Bearer {cle}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(requete, timeout=25) as reponse:
            return reponse.status, reponse.read().decode()[:300]
    except urllib.error.HTTPError as erreur:
        return erreur.code, erreur.read().decode()[:300]
    except Exception as erreur:
        return "ERR", f"{type(erreur).__name__}: {erreur}"


def montrer(libelle, resultat):
    code, corps = resultat
    verdict = "OK " if code in (200, 201, 204) else "KO "
    print(f"{verdict} {libelle:42s} {code}  {corps}")


LIGNE = {"type": "diagnostic", "requete": "test-permissions", "nb_resultats": 0}

print(f"projet : {URL}\n")

montrer("INSERT recherches (anon)",
        appel(ANON, "POST", "recherches", LIGNE))
montrer("INSERT clics (anon)",
        appel(ANON, "POST", "clics", {"produit_id": "diagnostic", "position": 0}))
montrer("SELECT recherches (anon)",
        appel(ANON, "GET", "recherches?select=id&limit=1"))
montrer("SELECT produits (anon)",
        appel(ANON, "GET", "produits?select=id&limit=1"))

if SERVICE:
    print()
    montrer("INSERT recherches (service_role)",
            appel(SERVICE, "POST", "recherches", LIGNE))

print("""
Lecture des résultats
  anon KO / service_role OK  -> il manque un GRANT ou une policy pour anon
  les deux KO                -> la table ou une colonne n'existe pas comme prévu
  message 'permission denied for table'            -> GRANT manquant
  message 'violates row-level security policy'     -> policy manquante
""")
