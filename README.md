# DressMe

Application de mode assistée par IA. Prototype d'apprentissage — Télécom Paris, 2026-2027.

## Les quatre briques

1. **Photo → produit** — retrouver un vêtement achetable à partir d'une photo.
2. **Composition de tenues** — proposer des outfits cohérents multi-marques autour d'une pièce.
3. **Essayage virtuel** — visualiser une tenue sur soi ou sur un mannequin.
4. **Recherche en langage naturel** — décrire ce qu'on cherche en une phrase.

## Stack envisagée

- Encodage : Marqo-FashionSigLIP (open_clip)
- Recherche vectorielle : PostgreSQL + pgvector (Supabase)
- API : FastAPI
- Front : web mobile

## État

Phase 0 — fondations.