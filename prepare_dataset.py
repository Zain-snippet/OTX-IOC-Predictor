"""
OTX Threat-Pulse ML Dataset Preparer
====================================
Builds a labeled, split dataset for training a threat-pulse completion
model in Google Colab. This script is pure pandas/JSON - no ML.

Outputs (written to ``output/``):
* ``pulses.parquet``  - one row per pulse: engineered features, raw text,
  multi-hot group/software labels, ``split_random`` (70/15/15 shuffle) and
  ``split_temporal`` (70/15/15 by ``created`` date).
* ``classes.json``    - class index -> {MITRE id, name} for groups/software.
* ``ioc_corpus.json`` - entity id -> known IOCs per type (for value retrieval).

Requires: pandas, numpy, joblib, pyarrow (or fastparquet for parquet output).
"""

import json
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(APP_DIR, "predictor_config.json")

DEFAULT_CONFIG = {
    "otx_input": os.path.join(APP_DIR, "..", "otx_fetcher", "initial_output", "otx_pulses.jsonl"),
    "enriched_input": os.path.join(APP_DIR, "..", "otx_enricher", "output", "otx_enriched_v1.json"),
    "mitre_input": os.path.join(APP_DIR, "..", "mitre", "output", "mitre_attacks.json"),
    "output_dir": "output",
    "min_class_support": 3,
    "random_train_size": 0.7,
    "random_valid_size": 0.15,
    "temporal_train_size": 0.7,
    "temporal_valid_size": 0.15,
}

# IOC types we engineer numeric features for (order defines feature columns).
IOC_TYPES = [
    "domain", "IPv4", "FileHash-SHA256", "FileHash-MD5", "FileHash-SHA1",
    "hostname", "URL", "CVE", "email", "YARA", "SSLCertFingerprint",
    "BitcoinAddress",
]

# The adversary field is the LABEL SOURCE (the enricher assigned the group from
# it), so it must never be a text feature - that is textbook target leakage.
# Only analyst-written prose that a real incomplete pulse would contain.
TEXT_FIELDS = ["name", "description"]

# Names of known groups/software are also stamped into descriptions by analysts
# (103/137 labeled pulses name their own group). Scrub them from the text so the
# model cannot learn "the name appears -> predict the name".
NAME_PLACEHOLDER = "[REDACTED]"


def build_name_scrubber(classes):
    """Compile a regex that redacts known group/software names from text."""
    names = [
        c["name"] for kind in ("groups", "software") for c in classes[kind]
        if c.get("name")
    ]
    if not names:
        return None
    names = sorted(set(names), key=len, reverse=True)
    pattern = r"\b(" + "|".join(re.escape(n) for n in names) + r")\b"
    return re.compile(pattern, re.IGNORECASE)


def scrub_text(text, scrubber):
    if not scrubber:
        return text
    return scrubber.sub(NAME_PLACEHOLDER, text)


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                cfg.update(data)
        except Exception:
            pass
    for key in ("min_class_support", "random_train_size", "random_valid_size",
                "temporal_train_size", "temporal_valid_size"):
        try:
            cfg[key] = float(cfg[key])
        except (TypeError, ValueError):
            cfg[key] = DEFAULT_CONFIG[key]
    return cfg


def _parse_date(raw):
    if not raw:
        return None
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except Exception:
        return None


def pulse_features(pulse):
    """Numeric feature dict for one pulse. Order follows IOC_TYPES."""
    counts = {t: 0 for t in IOC_TYPES}
    total = 0
    for ind in pulse.get("indicators") or []:
        if not isinstance(ind, dict):
            continue
        itype = ind.get("type")
        value = ind.get("indicator")
        if value is None or str(value).strip() == "":
            continue
        if itype in counts:
            counts[itype] += 1
        total += 1
    feats = {f"n_{t.lower().replace('-', '_').replace('.', '_')}": v
             for t, v in counts.items()}
    feats["n_iocs_total"] = total
    return feats


FEATURE_COLUMNS = (
    [f"n_{t.lower().replace('-', '_').replace('.', '_')}" for t in IOC_TYPES]
    + ["n_iocs_total"]
)


def _invert_labels(enriched):
    """Invert entity.pulse_ids -> pulse_id -> {kind: {entity_id}}."""
    pulse_labels = {}
    for kind in ("groups", "software"):
        for entity in enriched.get(kind, []):
            entity_id = entity.get("id")
            if not entity_id:
                continue
            for pid in entity.get("pulse_ids") or []:
                bucket = pulse_labels.setdefault(str(pid), {})
                bucket.setdefault(kind, set()).add(entity_id)
    return pulse_labels


def _class_columns(classes, kind):
    """Return list of column names like 'g_G0098' for a label kind."""
    prefix = {"groups": "g_", "software": "s_"}[kind]
    return [prefix + c["id"] for c in classes[kind]]


def build_classes(enriched, min_support):
    """Keep classes with >= min_support pulses; deterministic order."""
    classes = {"groups": [], "software": []}
    for kind in ("groups", "software"):
        items = []
        for entity in enriched.get(kind, []):
            if len(entity.get("pulse_ids") or []) >= min_support:
                items.append({"id": entity.get("id"), "name": entity.get("name")})
        items.sort(key=lambda x: x["id"])
        for i, item in enumerate(items):
            item["index"] = i
        classes[kind] = items
    return classes


def build_ioc_corpus(enriched):
    """entity id -> {ioc_type: [values]} for groups/software/techniques/tactics."""
    corpus = {}
    for kind in ("groups", "software", "techniques", "tactics"):
        corpus[kind] = {}
        for entity in enriched.get(kind, []):
            entity_id = entity.get("id")
            if entity_id:
                corpus[kind][entity_id] = entity.get("iocs") or {}
    return corpus


def add_splits(df, cfg):
    """Add split_random and split_temporal columns ('train'/'valid'/'test')."""
    rs = np.random.RandomState(42)
    shuffled = df.sample(frac=1.0, random_state=rs).reset_index(drop=True)
    n = len(shuffled)
    tr = int(cfg["random_train_size"] * n)
    va = int(cfg["random_valid_size"] * n)
    split_random = np.array(["test"] * n, dtype=object)
    split_random[:tr] = "train"
    split_random[tr:tr + va] = "valid"
    split_random[tr + va:] = "test"

    order = df["created_dt"].argsort(kind="mergesort").values
    sorted_df = df.iloc[order].reset_index(drop=True)
    m = len(sorted_df)
    trt = int(cfg["temporal_train_size"] * m)
    vat = int(cfg["temporal_valid_size"] * m)
    split_temporal = np.array(["test"] * m, dtype=object)
    split_temporal[:trt] = "train"
    split_temporal[trt:trt + vat] = "valid"
    split_temporal[trt + vat:] = "test"
    # restore original row order so both columns line up with df
    split_temporal = split_temporal[np.argsort(order)]

    df["split_random"] = split_random
    df["split_temporal"] = split_temporal
    return df


def main():
    cfg = load_config()
    output_dir = os.path.join(APP_DIR, cfg["output_dir"])
    os.makedirs(output_dir, exist_ok=True)

    otx_path = os.path.abspath(os.path.join(APP_DIR, cfg["otx_input"]))
    enriched_path = os.path.abspath(os.path.join(APP_DIR, cfg["enriched_input"]))
    mitre_path = os.path.abspath(os.path.join(APP_DIR, cfg["mitre_input"]))
    for label, path in (("OTX", otx_path), ("enriched", enriched_path),
                        ("MITRE", mitre_path)):
        if not os.path.exists(path):
            raise RuntimeError(f"{label} input not found: {path}")

    print(f"Loading pulses from {otx_path}")
    pulses = []
    with open(otx_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                pulses.append(json.loads(line))
    print(f"Loaded {len(pulses)} pulses")

    print(f"Loading enriched data from {enriched_path}")
    with open(enriched_path, "r", encoding="utf-8") as fh:
        enriched = json.load(fh)

    min_support = int(cfg["min_class_support"])
    classes = build_classes(enriched, min_support)
    print(f"Classes kept (support >= {min_support}): "
          f"{len(classes['groups'])} groups, {len(classes['software'])} software")

    pulse_labels = _invert_labels(enriched)
    scrubber = build_name_scrubber(classes)

    rows = []
    for pulse in pulses:
        pid = str(pulse.get("id"))
        feats = pulse_features(pulse)
        labels = pulse_labels.get(pid, {})
        row = {"pulse_id": pid}
        for field in TEXT_FIELDS:
            row[field] = scrub_text((pulse.get(field) or ""), scrubber)
        # adversary kept as metadata only - never in TEXT_FIELDS (label source)
        row["adversary"] = pulse.get("adversary") or ""
        # raw indicator values per type, for masked-IOC evaluation
        raw_by_type = {}
        for ind in pulse.get("indicators") or []:
            if not isinstance(ind, dict):
                continue
            value = ind.get("indicator")
            if value is None or str(value).strip() == "":
                continue
            raw_by_type.setdefault(ind.get("type") or "unknown", set()).add(str(value))
        row["indicators_json"] = json.dumps({k: sorted(v) for k, v in raw_by_type.items()})
        for col in FEATURE_COLUMNS:
            row[col] = feats[col]
        for kind in ("groups", "software"):
            for c in _class_columns(classes, kind):
                row[c] = 0
            for entity_id in labels.get(kind, set()):
                for c in _class_columns(classes, kind):
                    if c.endswith("_" + entity_id):
                        row[c] = 1
                        break
        created_dt = _parse_date(pulse.get("created"))
        row["created"] = pulse.get("created") or ""
        row["created_dt"] = created_dt.timestamp() if created_dt else 0.0
        rows.append(row)

    df = pd.DataFrame(rows, columns=(
        ["pulse_id"] + TEXT_FIELDS + ["adversary"] + ["indicators_json"] + FEATURE_COLUMNS
        + _class_columns(classes, "groups") + _class_columns(classes, "software")
        + ["created", "created_dt"]
    ))
    df = add_splits(df, cfg)

    corpus = build_ioc_corpus(enriched)

    parquet_path = os.path.join(output_dir, "pulses.parquet")
    classes_path = os.path.join(output_dir, "classes.json")
    corpus_path = os.path.join(output_dir, "ioc_corpus.json")

    df.to_parquet(parquet_path, index=False)
    with open(classes_path, "w", encoding="utf-8") as fh:
        json.dump(classes, fh, indent=2)
    with open(corpus_path, "w", encoding="utf-8") as fh:
        json.dump(corpus, fh, indent=2)

    print(f"Wrote {parquet_path}  ({len(df)} rows)")
    print(f"Wrote {classes_path}")
    print(f"Wrote {corpus_path}")
    print(f"Split_random counts: {dict(df['split_random'].value_counts().sort_index())}")
    print(f"Split_temporal counts: {dict(df['split_temporal'].value_counts().sort_index())}")
    print(f"Positive group labels: {int(df[_class_columns(classes, 'groups')].sum().sum())} "
          f"across {len(df)} pulses")


if __name__ == "__main__":
    main()
