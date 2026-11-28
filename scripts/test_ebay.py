import base64
import os

import httpx
from dotenv import load_dotenv

load_dotenv()
app_id = os.environ["EBAY_APP_ID"]
cert_id = os.environ["EBAY_CERT_ID"]

print("APP_ID  :", repr(app_id[:24]), "— longueur", len(app_id))
print("CERT_ID :", repr(cert_id[:8]), "— longueur", len(cert_id))

identifiants = base64.b64encode(f"{app_id}:{cert_id}".encode()).decode()
reponse = httpx.post(
    "https://api.ebay.com/identity/v1/oauth2/token",
    headers={
        "Authorization": f"Basic {identifiants}",
        "Content-Type": "application/x-www-form-urlencoded",
    },
    data={
        "grant_type": "client_credentials",
        "scope": "https://api.ebay.com/oauth/api_scope",
    },
    timeout=30,
)
print("\nStatut :", reponse.status_code)
print(reponse.text)