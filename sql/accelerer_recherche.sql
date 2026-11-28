-- Pourquoi la recherche dépassait le délai
--
-- L'index HNSW est sur produits.embedding, mais les filtres famille_img et
-- genre vivaient dans attributs. Une recherche filtrée devait donc joindre
-- deux tables ET trier par distance vectorielle : Postgres ne peut pas
-- combiner les deux, il finit par tout parcourir.
--
-- On recopie les trois colonnes qui servent à FILTRER dans produits. Les
-- colonnes qui servent seulement à AFFICHER (couleur, longueur) restent
-- dans attributs : elles sont jointes après le LIMIT, donc sur 25 lignes.

-- 1. Les colonnes de filtre, à côté du vecteur -------------------------

alter table produits add column if not exists famille_img text;
alter table produits add column if not exists genre       text;
alter table produits add column if not exists fond_clair  real;

update produits p
set famille_img = a.famille_img,
    genre       = a.genre,
    fond_clair  = a.fond_clair
from attributs a
where a.id = p.id;

-- 2. Les garder synchronisées sans y penser ---------------------------
-- Les scripts continuent d'écrire dans attributs ; le déclencheur reporte.

create or replace function refleter_attributs() returns trigger
language plpgsql as $$
begin
  update produits
  set famille_img = new.famille_img,
      genre       = new.genre,
      fond_clair  = new.fond_clair
  where id = new.id;
  return new;
end $$;

drop trigger if exists attributs_vers_produits on attributs;
create trigger attributs_vers_produits
after insert or update on attributs
for each row execute function refleter_attributs();

-- 3. Index de filtre ---------------------------------------------------

create index if not exists produits_filtre_idx
  on produits (famille_img, genre)
  where prix is not null and url_achat is not null;

-- 4. La fonction de recherche, sur une seule table --------------------
-- Tous les champs sont convertis explicitement : la fonction ne dépend
-- plus du type exact des colonnes, qui a déjà cassé une recréation.

do $$
declare f record;
begin
  for f in select p.oid::regprocedure as signature
           from pg_proc p join pg_namespace n on n.oid = p.pronamespace
           where n.nspname = 'public' and p.proname = 'chercher_produits'
  loop execute 'drop function ' || f.signature; end loop;
end $$;

create function chercher_produits(
  requete              vector(768),
  n                    integer default 10,
  achetables_seulement boolean default false,
  famille_voulue       text    default null,
  genre_voulu          text    default null
)
returns table (
  id            text,
  titre         text,
  categorie     text,
  chemin        text,
  marque        text,
  prix          numeric,
  devise        text,
  url_achat     text,
  url_image     text,
  source        text,
  famille       text,
  genre         text,
  fond_clair    real,
  couleur_img   text,
  couleur_titre text,
  longueur_img  text,
  score         double precision
)
language sql stable as $$
  select
    t.id, t.titre, t.categorie, t.chemin, t.marque, t.prix, t.devise,
    t.url_achat, t.url_image, t.source, t.famille, t.genre, t.fond_clair,
    a.couleur_img::text, a.couleur_titre::text, a.longueur_img::text,
    t.score
  from (
    -- Le tri vectoriel et les filtres, sur produits seule : l'index HNSW
    -- peut travailler.
    select
      p.id::text          as id,
      p.titre::text       as titre,
      p.categorie::text   as categorie,
      p.chemin::text      as chemin,
      p.marque::text      as marque,
      p.prix::numeric     as prix,
      p.devise::text      as devise,
      p.url_achat::text   as url_achat,
      p.url_image::text   as url_image,
      p.source::text      as source,
      p.famille_img::text as famille,
      p.genre::text       as genre,
      p.fond_clair::real  as fond_clair,
      (1 - (p.embedding <=> requete))::double precision as score
    from produits p
    where (not achetables_seulement
           or (p.prix is not null and p.url_achat is not null))
      and (famille_voulue is null or p.famille_img = famille_voulue)
      and (genre_voulu    is null or p.genre       = genre_voulu)
    order by p.embedding <=> requete
    limit n
  ) t
  -- La jointure n'intervient plus que sur les n lignes retenues.
  left join attributs a on a.id = t.id;
$$;

grant execute on function chercher_produits(vector, integer, boolean, text, text)
  to anon, service_role;

-- 5. Contrôle ----------------------------------------------------------

select count(*) as produits,
       count(famille_img) as avec_famille,
       count(genre) as avec_genre,
       count(fond_clair) as avec_photo
from produits;
