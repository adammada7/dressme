# DressMe

**Find a piece of clothing from a photo or a sentence.** Take a picture of something you saw, or type "short black leather jacket", and get similar items you can actually buy, with a direct link to each product.

**Live prototype:** https://dressme-production-58cd.up.railway.app

Personal project by Adam Safieddine (engineering student, Télécom Paris), started in September 2026. Built end to end, starting from zero in deep learning.

## Features

| Feature | Status |
|---|---|
| **Photo → product**: visually similar items for sale | Online |
| **Natural-language search**: a sentence gives the same kind of results | Online |
| **Outfit composition**: complete, consistent outfits around one item | In progress |
| **Personal wardrobe**: outfits from clothes you already own, buy only what is missing | Planned |
| **Virtual try-on** | Planned |

## How it works

A fashion-specific embedding model (**Marqo-FashionSigLIP**) maps images and text into the same vector space: similar clothes end up close together, and a sentence can be compared directly with an image. Nearest-neighbour search runs in **PostgreSQL + pgvector** with an HNSW index.

| Part | Technology |
|---|---|
| Encoding | Marqo-FashionSigLIP (open_clip, PyTorch) |
| Vector database | Supabase (PostgreSQL + pgvector, HNSW index) |
| API | FastAPI |
| Front end | HTML / CSS / JS, mobile first |
| Hosting | Railway (Docker container), EU region |
| Catalogue | eBay Browse API |

## Current state

- Catalogue of about 30,000 products, about 20,000 of them buyable (eBay Browse API) with price and link
- Image and text search working online
- Attribute extraction (colour, cut, length), product families and sub-families, style rules for outfits
- Pre-computed attribute vectors: cold start brought down to about 16 s
- eBay "marketplace account deletion" compliance implemented

## Privacy

Uploaded photos are processed in memory to compute the search, then deleted. They are not stored or shared. Infrastructure is hosted in the EU.

## Run locally

```bash
cp .env.example .env    # fill in Supabase and eBay keys
pip install -r requirements.txt
uvicorn api:app --reload
```

## Repository

| Files | Role |
|---|---|
| `api.py`, `search.py`, `search_db.py` | API and search |
| `encode.py`, `build_index.py`, `upload_index.py` | Embeddings and vector index |
| `ingest_ebay.py`, `download_*.py`, `upload_images.py` | Catalogue ingestion |
| `extraire_attributs.py`, `calculer_*.py`, `regles_couleur.py` | Attributes, families, colour rules |
| `tenues.py`, `composer.py` | Outfit composition |
| `evaluer.py`, `valider_*.py`, `tester_coherence.py` | Evaluation and checks |
| `*.sql` | Database schema and indexes |
| `web/` | Front end |

More details (in French): [ABOUT.md](ABOUT.md) · Ideas: [IDEES.md](IDEES.md)

## What I learned

Computer vision and embeddings, vector databases, REST APIs, containerisation and deployment, third-party API integration and compliance, designing an evaluation metric.
