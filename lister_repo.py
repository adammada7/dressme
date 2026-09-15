from huggingface_hub import list_repo_files

fichiers = list_repo_files("mvasil/polyvore-outfits", repo_type="dataset")
print(f"{len(fichiers)} fichiers dans le dépôt.\n")

# Aperçu : les 40 premiers, puis les extensions présentes
for f in fichiers[:40]:
    print(" ", f)

extensions = {}
for f in fichiers:
    ext = f.rsplit(".", 1)[-1] if "." in f else "(sans)"
    extensions[ext] = extensions.get(ext, 0) + 1
print("\nRépartition :", extensions)