"""
Build an 'incomplete' version of the real OTX pulses for testing predict.py.
Simulates missing data: drops adversary/MITRE fields and removes a random subset
of each pulse's IOCs (so some pulses lack domains, IPs, hashes, etc.).
Output: output/pulses_incomplete.json

IMPORTANT: by default this pulls from the FULL pulse set (the same data the
model trains on), so any predictions on it partly read back memorized answers.
For an honest production-style batch use --test-only, which restricts the
source to only the test-split pulses the model has never trained on.

Usage:
    python make_incomplete.py                 # all 940 pulses (training+holdout)
    python make_incomplete.py --test-only     # only the held-out test split
"""
import json
import os
import random
import sys

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(APP_DIR, "..", "otx_fetcher", "initial_output", "otx_pulses.jsonl")
OUT = os.path.join(APP_DIR, "output", "pulses_incomplete.json")

DROP_FIELDS = [
    "adversary", "attack_ids", "malware_families", "targeted_countries",
    "author", "author_name", "in_group", "references", "revision", "tags",
    "TLP", "is_subscribing", "created", "modified", "public",
]
KEEP_FIELDS = ["id", "name", "description", "indicators"]

test_only = "--test-only" in sys.argv
if test_only:
    import pandas as pd
    parquet = os.path.join(APP_DIR, "output", "pulses.parquet")
    df = pd.read_parquet(parquet)
    test_ids = set(df[df["split_random"] == "test"]["pulse_id"].astype(str))
    OUT = os.path.join(APP_DIR, "output", "pulses_incomplete_test.json")
    print(f"test-only mode: restricting to {len(test_ids)} test-split pulses")

rng = random.Random(42)

pulses = []
with open(SRC, "r", encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if line:
            pulses.append(json.loads(line))

if test_only:
    pulses = [p for p in pulses if str(p.get("id")) in test_ids]

out_pulses = []
for p in pulses:
    out = {k: p.get(k) for k in KEEP_FIELDS if k in p}
    inds = [i for i in (p.get("indicators") or []) if isinstance(i, dict) and i.get("indicator")]
    # drop a random 40-70% of indicators per pulse to simulate missing data
    if inds:
        keep_n = max(1, int(len(inds) * rng.uniform(0.3, 0.6)))
        keep_n = min(keep_n, len(inds))
        kept = rng.sample(inds, keep_n)
    else:
        kept = []
    out["indicators"] = [{"type": i.get("type"), "indicator": i.get("indicator")} for i in kept]
    out_pulses.append(out)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(out_pulses, fh, ensure_ascii=False, indent=1)

missing = {"domain": 0, "IPv4": 0, "FileHash-SHA256": 0}
for p in out_pulses:
    types = {i["type"] for i in p["indicators"]}
    for t in missing:
        if t not in types:
            missing[t] += 1

print(f"Wrote {OUT}")
print(f"Pulses: {len(out_pulses)}")
print(f"Pulses missing domain: {missing['domain']}, IPv4: {missing['IPv4']}, SHA256: {missing['FileHash-SHA256']}")
