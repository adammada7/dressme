# DressMe — retrouver un vêtement à partir d'une image

Projet personnel d'Adam Safieddine, élève ingénieur à Télécom Paris.
Démarré en septembre 2026.

---

## Le problème

Chercher un vêtement en ligne suppose de savoir le nommer. On repère une
pièce dans la rue, sur une photo, dans une vidéo — et il faut ensuite
deviner les bons mots-clés, puis parcourir des dizaines de pages sur chaque
site marchand. L'écart entre « je veux ça » et « je l'ai trouvé » reste
absurdement grand.

## Ce que fait DressMe

**Photo → produit.** L'utilisateur photographie un vêtement, l'application
lui propose des articles visuellement similaires disponibles à l'achat, avec
un lien direct vers chaque fiche produit.

**Recherche en langage naturel.** Une phrase — « une veste en cuir noire
courte » — donne le même type de résultats.

**Composition de tenues** *(en développement)*. À partir d'une pièce,
proposer des tenues complètes et cohérentes, multi-marques.

**Garde-robe personnelle** *(prévu)*. L'utilisateur photographie ce qu'il
possède ; l'application compose des tenues à partir de ses vêtements et ne
suggère à l'achat que les pièces réellement manquantes.

## Comment ça marche

Un modèle d'embedding spécialisé mode (Marqo-FashionSigLIP) transforme
images et textes en vecteurs dans un même espace : deux vêtements qui se
ressemblent y sont proches, et une phrase se compare directement à une
image. La recherche des plus proches voisins s'appuie sur PostgreSQL et
l'extension pgvector, avec un index HNSW.

| Brique | Choix technique |
|---|---|
| Encodage | Marqo-FashionSigLIP via open_clip |
| Base vectorielle | Supabase (PostgreSQL + pgvector, index HNSW) |
| API | FastAPI |
| Interface | HTML/CSS/JS, pensée mobile d'abord |
| Hébergement | Conteneur Docker, déployé sur Railway (région européenne) pendant la phase de test |

## État actuel

- Catalogue : ~30 000 produits, dont ~20 000 réellement achetables
  (via l'API eBay Browse) avec prix et lien d'achat
- Recherche par image et par texte fonctionnelle de bout en bout (déployée sur Railway pendant la phase de test)
- Conformité eBay « suppression de compte utilisateur » implémentée
- Candidatures en cours auprès de l'eBay Partner Network et d'Awin

## Feuille de route

| Étape | Objectif |
|---|---|
| Qualité de la recherche | Filtrage par catégorie, extraction d'attributs fins (longueur, coupe, couleur), détourage du vêtement |
| Composition de tenues | Règles de style, puis modèle de compatibilité entraîné sur le jeu de données Polyvore |
| Garde-robe | Comptes utilisateurs, garde-robe photographiée, tenues à partir de l'existant |
| Catalogues de marques | Flux d'affiliation (Awin) pour remplacer eBay par de vraies enseignes |
| Essayage virtuel | Visualisation d'une tenue sur l'utilisateur ou sur un mannequin |

## Modèle économique envisagé

Affiliation : une commission sur les achats effectués via les liens
proposés. Les liens affiliés sont signalés aux utilisateurs et n'influencent
pas le classement des résultats, qui repose uniquement sur la similarité
visuelle.

## Données personnelles

Les photos envoyées sont traitées en mémoire pour calculer la recherche,
puis supprimées. Elles ne sont ni stockées ni transmises à des tiers.
L'infrastructure est hébergée dans l'Union européenne.

## Ambition

Faire en sorte que n'importe quel vêtement aperçu quelque part devienne
trouvable et achetable en une photo — et qu'à terme l'application connaisse
assez bien la garde-robe et le goût de son utilisateur pour lui dire non
seulement où acheter, mais quoi porter.

## Ce que ce projet m'a appris

Vision par ordinateur et embeddings, bases de données vectorielles, API REST,
conteneurisation et déploiement, intégration d'API tierces et conformité
réglementaire, conception d'une métrique d'évaluation. Construit de bout en
bout, en partant de zéro en apprentissage profond.
