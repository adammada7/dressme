from huggingface_hub import HfApi

info = HfApi().repo_info("mvasil/polyvore-outfits", repo_type="dataset", files_metadata=True)

total = 0
for f in sorted(info.siblings, key=lambda s: -(s.size or 0))[:12]:
    mo = (f.size or 0) / 1e6
    total += mo
    print(f"{mo:10.1f} Mo   {f.rfilename}")
print(f"\nTotal des 12 plus gros : {total:.0f} Mo")