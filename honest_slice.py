"""Filter an existing predictions_vN.json down to only the pulses that were
in the valid/test split (never seen in training) - the 658 pulses drawn from
`train` are memorized and inflate confidence/coverage numbers, so any
"production" read that includes them is measuring the wrong thing.

Usage: python honest_slice.py output/predictions_v3.json
"""
import json
import sys
import pandas as pd

pred_path = sys.argv[1] if len(sys.argv) > 1 else "output/predictions_v3.json"

df = pd.read_parquet("output/pulses.parquet")
holdout_ids = set(df[df["split_random"].isin(["valid", "test"])]["pulse_id"])
print(f"held-out (never trained on): {len(holdout_ids)} pulses")

preds = json.load(open(pred_path, encoding="utf-8"))["predictions"]
honest = [p for p in preds if p["pulse_id"] in holdout_ids]
print(f"filtered to {len(honest)} genuinely unseen pulses (from {len(preds)} total)")

abstained = sum(1 for p in honest if p.get("abstained"))
confident_groups = sum(1 for p in honest if p.get("predicted_groups"))
print(f"abstained: {abstained} ({abstained/len(honest):.1%})")
print(f"confident group predictions: {confident_groups} ({confident_groups/len(honest):.1%})")

from collections import Counter
top = Counter()
for p in honest:
    g = p.get("predicted_groups", [])
    if g:
        top[g[0]["name"]] += 1
print("top group among confident (honest, unseen-only):")
for name, n in top.most_common(6):
    print(f"  {n:4d}  {name}")
