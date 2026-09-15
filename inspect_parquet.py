import pandas as pd

df = pd.read_parquet("data/polyvore-annotations/data/nondisjoint/validation.parquet")

print(f"{len(df)} lignes, {len(df.columns)} colonnes\n")
print("Colonnes :", df.columns.tolist(), "\n")

premiere = df.iloc[0]
for col in df.columns:
    valeur = premiere[col]
    apercu = repr(valeur)
    if len(apercu) > 200:
        apercu = apercu[:200] + f"...  [{type(valeur).__name__}, {len(apercu)} caractères]"
    print(f"{col} :\n  {apercu}\n")