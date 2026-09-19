FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Le modèle est téléchargé une fois, à la construction de l'image.
ENV HF_HOME=/app/.cache/huggingface
ENV HF_HUB_DISABLE_TELEMETRY=1
RUN python -c "import open_clip; open_clip.create_model_and_transforms('hf-hub:Marqo/marqo-fashionSigLIP'); open_clip.get_tokenizer('hf-hub:Marqo/marqo-fashionSigLIP')"

# Au démarrage, interdiction de contacter Hugging Face : tout est déjà en cache.
# Sans cette ligne, chaque démarrage attend une réponse réseau qui peut ne
# jamais venir — c'est un démarrage qui se fige, pas un plantage.
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

COPY . .

CMD uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}
