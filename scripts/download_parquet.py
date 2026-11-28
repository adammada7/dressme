from huggingface_hub import hf_hub_download

chemin = hf_hub_download(
    repo_id="mvasil/polyvore-outfits",
    repo_type="dataset",
    filename="data/nondisjoint/validation.parquet",
    local_dir="data/polyvore-annotations",
)
print("Téléchargé :", chemin)