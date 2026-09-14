from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="mvasil/polyvore-outfits",
    repo_type="dataset",
    local_dir="data/polyvore-annotations",
    allow_patterns=["*.json"],
)
print("Terminé.")