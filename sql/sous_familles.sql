-- Sous-familles : la granularité qui manquait pour que le style puisse
-- trancher. « vestes » mélangeait blazers, bombers, manteaux et vestes en
-- jean — aucune règle ne pouvait distinguer habillé de streetwear.

drop table if exists sous_familles;
create table sous_familles (
  categorie     text primary key,
  sous_famille  text not null
);

insert into sous_familles (categorie, sous_famille) values
  -- hauts
  ('men t-shirt',        'tshirt'),
  ('women t-shirt',      'tshirt'),
  ('women top',          'top'),
  ('men polo',           'polo'),
  ('men shirt',          'chemise'),
  ('women blouse',       'chemise'),
  ('men hoodie',         'sweat_capuche'),
  ('hoodie',             'sweat_capuche'),
  ('men sweatshirt',     'sweat'),
  ('men knit sweater',   'pull'),
  ('women knit sweater', 'pull'),
  ('knit sweater',       'pull'),
  ('women cardigan',     'cardigan'),
  -- bas
  ('men jeans',          'jean'),
  ('women jeans',        'jean'),
  ('men chinos',         'chino'),
  ('men trousers',       'pantalon'),
  ('women trousers',     'pantalon'),
  ('men shorts',         'short'),
  ('women shorts',       'short'),
  ('women skirt',        'jupe'),
  -- vestes
  ('blazer',             'blazer'),
  ('denim jacket',       'veste_jean'),
  ('leather jacket',     'veste_cuir'),
  ('bomber jacket',      'blouson'),
  ('men jacket',         'blouson'),
  ('puffer jacket',      'doudoune'),
  ('wool coat',          'manteau'),
  ('trench coat',        'manteau'),
  -- chaussures
  ('men sneakers',       'sneakers'),
  ('women sneakers',     'sneakers'),
  ('men boots',          'bottes'),
  ('women boots',        'bottes'),
  ('men loafers',        'mocassins'),
  ('women heels',        'talons'),
  ('women sandals',      'sandales'),
  -- accessoires
  ('baseball cap',       'casquette'),
  ('leather belt',       'ceinture'),
  ('women handbag',      'sac'),
  ('sunglasses',         'lunettes'),
  ('wool scarf',         'echarpe'),
  -- robes
  ('women dress',        'robe'),
  ('women summer dress', 'robe'),
  ('women jumpsuit',     'combinaison');

grant select on table sous_familles to anon;
grant select on table sous_familles to service_role;

alter table sous_familles enable row level security;
drop policy if exists lecture_anon_sous_familles on sous_familles;
create policy lecture_anon_sous_familles on sous_familles
  for select to anon using (true);

-- Contrôle : toute catégorie du catalogue doit avoir une sous-famille.
select p.categorie, count(*) as produits_orphelins
from produits p
left join sous_familles sf on sf.categorie = p.categorie
where sf.sous_famille is null and p.source = 'ebay'
group by p.categorie
order by 2 desc;
