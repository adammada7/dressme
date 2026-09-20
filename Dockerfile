FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/.cache/huggingface
ENV HF_HUB_DISABLE_TELEMETRY=1
ENV CACHE_ATTRIBUTS=/app/cache_attributs.npz

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Tout ce qui est lent se fait ici, une fois, à la construction :
# le modèle est rapatrié et les vecteurs d'attributs sont calculés puis gravés
# dans l'image. Sans ça, le démarrage du conteneur dure près de trois minutes
# et Railway abandonne avant la fin.
COPY precharger.py attributs_requete.py ./
RUN python precharger.py

# Contrôle : on refait le parcours du démarrage, réseau coupé. Le temps affiché
# ici est celui qu'attendra Railway en production.
RUN HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python precharger.py --verifier \
    || echo "ATTENTION : le demarrage aura besoin du reseau"

# Le réseau reste autorisé au démarrage, mais ne peut plus faire attendre
# indéfiniment : passé ces délais, huggingface_hub se rabat sur le cache.
ENV HF_HUB_ETAG_TIMEOUT=10
ENV HF_HUB_DOWNLOAD_TIMEOUT=60

COPY . .

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
