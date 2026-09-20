# Idées et carnet de bord

Règle : j'écris, je n'implémente pas. Tri mensuel.

---

## Fonctionnalités décidées (dans l'ordre)

1. **Qualité de la recherche** — filtrage par catégorie, extraction
   d'attributs fins (longueur, coupe, couleur, matière), détourage du
   vêtement avant encodage.
2. **Composition de tenues** — règles de style d'abord, puis modèle de
   compatibilité entraîné sur Polyvore.
3. **Garde-robe personnelle** — l'utilisateur photographie ses vêtements ;
   tenues composées à partir de ce qu'il possède, achats suggérés uniquement
   pour combler les manques.
4. **Catalogues de marques réelles** — flux d'affiliation Awin, Uniqlo en
   priorité, pour remplacer progressivement eBay.
5. **Modélisation du goût** — questionnaire à l'inscription, puis
   apprentissage à partir des recherches et des clics.
6. **Essayage virtuel** — sur photo de l'utilisateur ou sur mannequin.
   En dernier : licences non commerciales sur les meilleurs modèles
   ouverts, et qualité fragile sur les photos du quotidien.

## Limites connues, à traiter

- Le modèle capte le **type** de vêtement mais pas les attributs fins :
  un short renvoie des shorts, mais pas de la bonne longueur.
- Écart entre les photos de catalogue (détourées, fond blanc) et les photos
  réelles (arrière-plan, plis, éclairage). Piste : segmentation.
- Les ~10 000 produits Polyvore n'ont ni prix ni lien : utiles pour les
  tenues, filtrés hors des résultats d'achat.
- Filtrer après un index HNSW peut renvoyer moins de résultats que demandé.
- eBay n'est pas la cible finale : marketplace, pas de marques identifiables.

## Idées à explorer

**Les dupes.** « Cette veste à 400 € — trouve-moi l'équivalent à moins de
60 € ». Techniquement, c'est la recherche actuelle plus un filtre de prix.
Peu de travail, accroche produit très forte.

**Modifier une requête par du texte.** Partir d'une photo et ajouter
« mais en noir », « mais plus habillé ». Les embeddings image et texte
vivent dans le même espace : on peut combiner les deux vecteurs. Original
et faisable.

**Photo d'une tenue entière.** Détecter plusieurs vêtements sur une même
photo, puis chercher chaque pièce séparément. C'est le vrai geste des gens :
on photographie quelqu'un dans la rue, pas un vêtement isolé.

**Garde-robe capsule.** « Quelles trois pièces ajouter à ma garde-robe pour
maximiser le nombre de tenues possibles ? » Problème d'optimisation
combinatoire, très différenciant, et personne ne le fait.

**Score de cohérence.** L'utilisateur compose une tenue lui-même,
l'application la note et suggère quoi changer.

**Partage d'une tenue** par lien public — la seule boucle virale naturelle
de ce produit.

**Alerte prix et disponibilité** sur un article repéré.

**Historique de recherche** — à activer tôt : c'est la matière première
gratuite de la future modélisation du goût.

**Import de garde-robe depuis les confirmations de commande.** Puissant,
mais très intrusif. À n'envisager qu'avec un consentement explicite et une
vraie réflexion sur la vie privée. Probablement à écarter.

## Questions ouvertes

- **Le nom.** « DressMe » est très pris. Pistes : Sosie, Repère, Pareil.
  Vérifier domaine et INPI avant de trancher.
- **Le segment de départ** : couvrir toute la mode, ou être excellent sur
  une catégorie (sneakers, vestes) ? L'étroit gagne souvent au début.
- **Femme ou homme d'abord ?** Le marché femme est plus large, le marché
  homme moins servi.
- **Statut juridique** si les commissions deviennent réelles
  (micro-entrepreneur ?).
- **Coût à l'échelle** : 100 000 produits demandent une carte graphique
  louée pour l'encodage et un forfait Supabase payant.

## Mesures

| Date | Précision catégorielle @10 | Note |
|---|---|---|
| | | référence à établir avec `evaluer.py` |

## Mesures

| Date | Catégorie @10 | Couleur (titres) @10 | Note |
|---|---|---|---|
| 19/09 | 59,7 % | — | référence, échantillon déséquilibré (72,9 % trompeur) |
| 19/09 | 60,1 % | 46,6 % | échantillon équilibré, sans reclassement |
| 19/09 | 60,0 % | 50,3 % | avec reclassement par attributs — **déployé** |

Prédiction de la couleur d'une requête : 75 %.
Plafond de l'approche par attributs zéro-shot : le prédicteur lui-même.
## À faire plus tard

### Alerte « la même en moins cher » (20/09)

Quand une pièce est proposée, chercher dans le catalogue s'il en existe
une très ressemblante à un prix nettement inférieur, et le signaler sur
la carte du produit.

Techniquement c'est peu de travail : les vecteurs sont déjà là, il suffit
de chercher les voisins du produit affiché et de ne retenir que ceux dont
le prix est sensiblement plus bas. Toute la difficulté est dans le seuil
de ressemblance. Trop bas, on propose un autre vêtement et on perd la
confiance de l'utilisateur ; trop haut, on ne propose jamais rien.

Ce seuil ne se devine pas, il se mesure : prendre des paires de produits
dont on sait qu'ils sont le même article (mêmes titres de vendeurs eBay,
par exemple), regarder la distribution de leur similarité, et la comparer
à celle de paires de produits simplement proches. Le seuil se place là où
les deux distributions se séparent.

Intérêt commercial : c'est exactement le genre de fonctionnalité qui fait
revenir un utilisateur, et elle renforce la promesse de départ — éviter de
parcourir des pages et des pages.

### Ingestion Awin

En attente : Bodycross accepté, les autres annonceurs n'ont pas encore
répondu. Écrire `ingest_awin.py` quand le catalogue accessible justifiera
le travail.

### Cahier des charges des tenues (20/09)

Quatre manques constatés sur la première version de la composition.

**Partir d'une photo.** Aujourd'hui une tenue se construit autour d'un
produit du catalogue. Il faut pouvoir photographier un vêtement qu'on
possède et composer autour de lui. Techniquement ça ne demande pas de
nouveau modèle : l'image donne un vecteur, et les prédicteurs zéro-shot
existants donnent la famille, le genre et la couleur. C'est une pièce de
départ « virtuelle », qui n'a pas besoin d'exister en base.

**Choisir les emplacements.** L'utilisateur coche ce qu'il veut :
chaussures, veste, accessoires, ou seulement un bas.

**Des emplacements qui dépendent vraiment de la pièce.** Les six familles
actuelles sont trop grossières. Sous un pull, proposer un t-shirt ne sert
à rien — au mieux un uni ou un débardeur ; c'est le bas qui est
intéressant. Il faut une sous-famille (pull, sweatshirt, chemise, t-shirt,
jean, jogging, chino…) pour écrire ce genre de règle.

**Une identité par tenue.** Les trois propositions actuelles diffèrent
seulement par un décalage de rang dans la même liste de candidats : même
structure, articles interchangeables. Il faut faire varier la structure
elle-même et imposer un écart minimal entre les variantes.

**Apprendre des choix.** Retenir qu'avec un sweatshirt l'utilisateur part
plutôt sur un jean, un jogging ou un chino, adapter les chaussures en
conséquence, proposer des casquettes s'il les aime et les accorder au bas.
Ça ne demande pas de comptes utilisateurs pour démarrer : un identifiant
d'appareil et une table de choix suffisent à amorcer.
