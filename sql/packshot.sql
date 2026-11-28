-- Qualité de la photo produit, mesurée sur l'image elle-même.
--   fond_clair : part du pourtour proche du blanc      (packshot studio)
--   fond_uni   : part du pourtour proche de sa médiane (fond uniforme,
--                même s'il est gris ou coloré)
alter table attributs add column if not exists fond_clair real;
alter table attributs add column if not exists fond_uni   real;

-- Les scripts d'ingestion écrivent avec service_role, l'API lit avec anon.
grant select on table attributs to anon;

-- Contrôle une fois le calcul terminé.
select
  count(*)                                  as total,
  count(fond_clair)                         as mesures,
  round(avg(fond_clair)::numeric, 3)        as moyenne,
  count(*) filter (where fond_clair > 0.85) as vrais_packshots
from attributs;
