"""
OTX Threat-Pulse Completer (Inference)
======================================
Loads a trained model (from the Colab notebook) plus the class index and IOC
corpus, then completes incomplete threat pulses.

Input: a JSONL file (one pulse per line) or a JSON file (single pulse or an
array of pulses) - the same shape as an OTX pulse, with whatever IOC and text
fields are present and the missing ones omitted.

Output (written to ``output/predictions_vN.json``, never overwrites):
For each pulse:
* ``predicted_groups`` / ``predicted_software`` - top predictions + confidence
* ``predicted_techniques`` / ``predicted_tactics`` - derived from predicted
  groups/software via the MITRE ``uses`` relationship graph
* ``predicted_types`` - IOC types the model expects to be present
* ``suggested_iocs`` - ranked candidate IOCs per type pulled from the predicted
  entities' known corpus (retrieval, not generation)
* ``observed`` vs ``predicted`` flags

Requires: numpy, scikit-learn, joblib (loads model.pkl produced by the notebook).
"""

import json
import os
import re
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import scipy.sparse as sp

from prepare_dataset import (FEATURE_COLUMNS, TEXT_FIELDS, pulse_features,
                             build_name_scrubber, scrub_text)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(APP_DIR, "output")
CONFIG_FILE = os.path.join(APP_DIR, "predictor_config.json")

DEFAULT_CONFIG = {
    "model_file": os.path.join(OUTPUT_DIR, "model.pkl"),
    "classes_file": os.path.join(OUTPUT_DIR, "classes.json"),
    "corpus_file": os.path.join(OUTPUT_DIR, "ioc_corpus.json"),
    "mitre_input": os.path.join(APP_DIR, "..", "mitre", "output", "mitre_attacks.json"),
    "output_file": "predictions",
    "top_n_suggestions": 10,
    "max_entities": 5,
    "min_confidence": 0.05,
}

# tokenize for text similarity used to rank suggested IOCs
_TOKEN_SPLIT = re.compile(r"[\s,;()\[\]/|+&_-]+")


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
    for key in ("top_n_suggestions", "max_entities", "min_confidence"):
        try:
            cfg[key] = float(cfg[key])
        except (TypeError, ValueError):
            cfg[key] = DEFAULT_CONFIG[key]
    return cfg


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def next_output_path(base_name):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    version = 1
    while True:
        candidate = os.path.join(OUTPUT_DIR, f"{base_name}_v{version}.json")
        if not os.path.exists(candidate):
            return candidate
        version += 1


def load_pulses(path):
    """Accept .jsonl (one pulse per line) or .json (object or array)."""
    with open(path, "r", encoding="utf-8-sig") as fh:
        text = fh.read()
    stripped = text.strip()
    if stripped.startswith("["):
        return json.loads(stripped)
    if stripped.startswith("{"):
        return [json.loads(stripped)]
    pulses = []
    for line in stripped.splitlines():
        line = line.strip()
        if line:
            pulses.append(json.loads(line))
    return pulses


def build_uses_graph(mitre):
    """source_type/id -> set of technique ids (from 'uses' relationships)."""
    uses = {}
    for rel in mitre.get("relationships", []):
        if rel.get("relationship_type") != "uses":
            continue
        if rel.get("target_type") != "technique":
            continue
        src = (rel.get("source_type"), rel.get("source_id"))
        if src[0] in ("group", "software") and src[1]:
            uses.setdefault(src, set()).add(rel.get("target_id"))
    return uses


def build_tactic_map(mitre):
    """technique id -> tactic shortnames (from each technique's 'tactics')."""
    tech = {}
    for t in mitre.get("techniques", []):
        tech[t.get("id")] = (t.get("name"), t.get("tactics") or [])
    return tech


def derive_techniques_tactics(predicted, mitre):
    """Given predicted (kind, id, conf) list, return techniques + tactics."""
    uses = build_uses_graph(mitre)
    tech_map = build_tactic_map(mitre)
    tech_by_id = {}
    tactic_names = {}
    for kind, entity_id, conf in predicted:
        if (kind, entity_id) not in uses:
            continue
        for tid in uses[(kind, entity_id)]:
            agg = tech_by_id.setdefault(tid, 0.0)
            tech_by_id[tid] = max(agg, conf)
            name, tactics = tech_map.get(tid, (None, []))
            for tac in tactics:
                tactic_names.setdefault(tac, 0.0)
                tactic_names[tac] = max(tactic_names[tac], conf)
    techniques = sorted(
        ({"id": tid, "name": (tech_map.get(tid) or (None,))[0], "confidence": conf}
         for tid, conf in tech_by_id.items()),
        key=lambda x: -x["confidence"],
    )[:50]
    tactics = sorted(
        ({"shortname": name, "confidence": conf} for name, conf in tactic_names.items()),
        key=lambda x: -x["confidence"],
    )
    return techniques, tactics


def suggest_iocs(predicted, corpus, known_values, top_n, max_entities):
    """Rank candidate IOCs from the predicted entities' corpora.

    Score = entity confidence. Values already present in the input are excluded.
    Returns {ioc_type: [{value, score, entities}]} limited to top_n per type.
    """
    type_pool = {}
    kind_map = {"group": "groups", "software": "software",
                "technique": "techniques", "tactic": "tactics"}
    for kind, entity_id, conf in predicted[:max_entities]:
        kind = kind_map.get(kind, kind)
        if kind not in corpus:
            continue
        iocs = corpus[kind].get(entity_id, {})
        for itype, values in iocs.items():
            pool = type_pool.setdefault(itype, {})
            for value in values:
                if value in known_values:
                    continue
                entry = pool.setdefault(value, {"score": 0.0, "entities": set()})
                entry["score"] = max(entry["score"], conf)
                entry["entities"].add(entity_id)
    suggestions = {}
    for itype, pool in type_pool.items():
        ranked = sorted(pool.items(), key=lambda kv: -kv[1]["score"])
        suggestions[itype] = [
            {"value": v, "score": round(info["score"], 4),
             "entities": sorted(info["entities"])}
            for v, info in ranked[:top_n]
        ]
    return suggestions


def _indicator_type_counts(pulse):
    """Count IOC values per type and the set of known values already present."""
    counts = {t: 0 for t in FEATURE_COLUMNS}
    known = set()
    for ind in pulse.get("indicators") or []:
        if not isinstance(ind, dict):
            continue
        itype = ind.get("type")
        value = ind.get("indicator")
        if value is None or str(value).strip() == "":
            continue
        known.add(str(value))
        col = f"n_{str(itype).lower().replace('-', '_').replace('.', '_')}"
        if col in counts:
            counts[col] += 1
    return counts, known


def predict_pulse(pulse, model, classes, corpus, mitre, cfg, scrubber=None):
    """Complete a single incomplete pulse."""
    # Scrub each text field the SAME way prepare_dataset.py does, then join -
    # this keeps inference input byte-identical to training text so the
    # vectorizer sees no distribution drift.
    text = " ".join(
        scrub_text((pulse.get(f) or ""), scrubber) for f in TEXT_FIELDS
    )
    counts, known = _indicator_type_counts(pulse)

    numeric = [[counts.get(c, 0) for c in model["numeric_cols"]]]
    if "vectorizer" in model and "scaler" in model:
        import pandas as pd
        X_text = model["vectorizer"].transform([text])
        num_df = pd.DataFrame(numeric, columns=model["numeric_cols"])
        X_num = model["scaler"].transform(num_df)
        X = sp.hstack([X_text, sp.csr_matrix(X_num)]).tocsr()
    else:
        # backward-compatible: old model bundled the ColumnTransformer as 'prep'
        import pandas as pd
        row_df = pd.DataFrame([{
            "text": text,
            **{c: counts.get(c, 0) for c in model["numeric_cols"]},
        }])
        X = model["prep"].transform(row_df)

    group_cols = model["group_columns"]
    soft_cols = model["software_columns"]
    top_k = int(cfg["max_entities"])
    min_conf = float(cfg["min_confidence"])

    def topk(proba, columns):
        """Top-k classes above the confidence floor (abstention threshold)."""
        out = []
        for i, col in enumerate(columns):
            p = float(proba[0, i])
            if p >= min_conf:
                out.append((col.split("_", 1)[1], p))
        out.sort(key=lambda x: -x[1])
        return out[:top_k]

    predicted = []
    if len(group_cols) and model.get("groups"):
        proba = model["groups"].predict_proba(X)
        for entity_id, p in topk(proba, group_cols):
            predicted.append(("group", entity_id, p))
    if len(soft_cols) and model.get("software"):
        proba = model["software"].predict_proba(X)
        for entity_id, p in topk(proba, soft_cols):
            predicted.append(("software", entity_id, p))

    # Abstention: if nothing clears the confidence floor, don't stamp a guess.
    abstained = len(predicted) == 0

    name_of = {c["id"]: c["name"] for c in classes["groups"] + classes["software"]}

    # type presence - keep types with probability > 0.5 (binary, more balanced)
    predicted_types = []
    if model.get("type_models"):
        for itype, clf in model["type_models"].items():
            if clf is None:
                continue
            p = float(clf.predict_proba(X)[0, 1])
            if p >= 0.5:
                predicted_types.append({"type": itype, "confidence": round(p, 4)})
        predicted_types.sort(key=lambda x: -x["confidence"])

    techniques, tactics = derive_techniques_tactics(predicted, mitre)

    suggestions = suggest_iocs(
        predicted, corpus, known,
        int(cfg["top_n_suggestions"]), int(cfg["max_entities"]),
    )

    observed_ioc_types = sorted(set(
        (ind.get("type") or "unknown")
        for ind in pulse.get("indicators") or []
        if isinstance(ind, dict) and ind.get("indicator")
    ))

    return {
        "pulse_id": pulse.get("id"),
        "name": pulse.get("name"),
        "abstained": abstained,
        "predicted_groups": [
            {"id": eid, "name": name_of.get(eid), "confidence": round(p, 4)}
            for kind, eid, p in predicted if kind == "group"
        ],
        "predicted_software": [
            {"id": eid, "name": name_of.get(eid), "confidence": round(p, 4)}
            for kind, eid, p in predicted if kind == "software"
        ],
        "predicted_techniques": techniques,
        "predicted_tactics": tactics,
        "predicted_types": predicted_types,
        "observed_ioc_types": observed_ioc_types,
        "suggested_iocs": suggestions,
    }


def main():
    cfg = load_config()
    if len(sys.argv) < 2:
        default = os.path.join(APP_DIR, "output/pulses_incomplete.json")
        if os.path.exists(default):
            input_path = default
            print(f"No input file given - using default: {input_path}")
        else:
            print("Usage: python predict.py <pulses.jsonl|pulses.json>")
            sys.exit(1)
    else:
        input_path = os.path.abspath(sys.argv[1])
    if not os.path.exists(input_path):
        print(f"Input not found: {input_path}")
        print("Usage: python predict.py <pulses.jsonl|pulses.json>")
        sys.exit(1)

    model_path = os.path.abspath(os.path.join(APP_DIR, cfg["model_file"]))
    classes_path = os.path.abspath(os.path.join(APP_DIR, cfg["classes_file"]))
    corpus_path = os.path.abspath(os.path.join(APP_DIR, cfg["corpus_file"]))
    mitre_path = os.path.abspath(os.path.join(APP_DIR, cfg["mitre_input"]))
    for label, path in (("model", model_path), ("classes", classes_path),
                        ("corpus", corpus_path), ("MITRE", mitre_path)):
        if not os.path.exists(path):
            print(f"{label} not found: {path}. Train the model first (Colab).")
            sys.exit(1)

    print(f"Loading model from {model_path}")
    model = joblib.load(model_path)
    with open(classes_path, "r", encoding="utf-8") as fh:
        classes = json.load(fh)
    with open(corpus_path, "r", encoding="utf-8") as fh:
        corpus = json.load(fh)
    with open(mitre_path, "r", encoding="utf-8") as fh:
        mitre = json.load(fh)

    pulses = load_pulses(input_path)
    print(f"Loaded {len(pulses)} pulse(s)")

    # scrubber must match training-time text preprocessing exactly
    scrubber = build_name_scrubber(classes)

    results = [predict_pulse(p, model, classes, corpus, mitre, cfg, scrubber)
               for p in pulses]

    doc = {
        "generated": utc_now_iso(),
        "input_file": input_path,
        "count": len(results),
        "predictions": results,
    }
    output_path = next_output_path(cfg["output_file"])
    tmp = output_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, output_path)
    print(f"Wrote {output_path}")
    return output_path


if __name__ == "__main__":
    main()
