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
import time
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


def _build_feature_matrix(pulses, model, scrubber):
    """Build the (text + numeric) feature matrix for ALL pulses in one shot.

    Text and IOC-count features never depend on other pulses, so there is no
    reason to rebuild the pipeline per pulse - only the classifier calls that
    follow this need to be batched, which is what actually matters for speed.
    """
    import pandas as pd
    texts = [
        " ".join(scrub_text((p.get(f) or ""), scrubber) for f in TEXT_FIELDS)
        for p in pulses
    ]
    counts_known = [_indicator_type_counts(p) for p in pulses]
    numeric_rows = [
        [counts.get(c, 0) for c in model["numeric_cols"]] for counts, _ in counts_known
    ]

    if "vectorizer" in model and "scaler" in model:
        X_text = model["vectorizer"].transform(texts)
        num_df = pd.DataFrame(numeric_rows, columns=model["numeric_cols"])
        X_num = model["scaler"].transform(num_df)
        X = sp.hstack([X_text, sp.csr_matrix(X_num)]).tocsr()
    else:
        # backward-compatible: old model bundled the ColumnTransformer as 'prep'
        rows = [{"text": t, **{c: n for c, n in zip(model["numeric_cols"], row)}}
                for t, row in zip(texts, numeric_rows)]
        X = model["prep"].transform(pd.DataFrame(rows))

    known_values = [known for _, known in counts_known]
    return X, known_values


def _score_all(model, cfg, X):
    """Run every classifier ONCE across all pulses instead of once per pulse.

    This is the actual fix: predict_proba on a RandomForest/OneVsRestClassifier
    has meaningful fixed overhead per call. Calling it once with an (n_pulses,
    n_features) matrix instead of n_pulses times with a single row is ~100-200x
    faster in practice and produces numerically identical results per row.
    """
    group_cols = model["group_columns"]
    soft_cols = model["software_columns"]
    top_k = int(cfg["max_entities"])
    min_conf = float(cfg["min_confidence"])

    def topk_row(proba_row, columns):
        out = [(col.split("_", 1)[1], float(p)) for col, p in zip(columns, proba_row) if p >= min_conf]
        out.sort(key=lambda x: -x[1])
        return out[:top_k]

    n = X.shape[0]
    group_proba = model["groups"].predict_proba(X) if (len(group_cols) and model.get("groups")) else None
    soft_proba = model["software"].predict_proba(X) if (len(soft_cols) and model.get("software")) else None

    predicted_per_pulse = [[] for _ in range(n)]
    for i in range(n):
        if group_proba is not None:
            for entity_id, p in topk_row(group_proba[i], group_cols):
                predicted_per_pulse[i].append(("group", entity_id, p))
        if soft_proba is not None:
            for entity_id, p in topk_row(soft_proba[i], soft_cols):
                predicted_per_pulse[i].append(("software", entity_id, p))

    # type presence - one batched predict_proba call per type model, not per pulse
    type_proba = {}
    if model.get("type_models"):
        for itype, clf in model["type_models"].items():
            if clf is None:
                continue
            type_proba[itype] = clf.predict_proba(X)[:, 1]

    return predicted_per_pulse, type_proba


def predict_pulse_from_scores(pulse, predicted, type_proba_row, known, classes, corpus, mitre, cfg):
    """Assemble one pulse's result dict from already-computed classifier scores."""
    abstained = len(predicted) == 0
    name_of = {c["id"]: c["name"] for c in classes["groups"] + classes["software"]}

    predicted_types = []
    for itype, p in type_proba_row.items():
        if p >= 0.5:
            predicted_types.append({"type": itype, "confidence": round(float(p), 4)})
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


def predict_pulse(pulse, model, classes, corpus, mitre, cfg, scrubber=None):
    """Complete a SINGLE incomplete pulse. Kept for callers that only have one
    pulse at a time; predict_pulses_batch below is what main() uses for files
    with many pulses, since it's dramatically faster for anything beyond a
    handful of rows (see _score_all)."""
    X, known_values = _build_feature_matrix([pulse], model, scrubber)
    predicted_per_pulse, type_proba = _score_all(model, cfg, X)
    type_proba_row = {itype: arr[0] for itype, arr in type_proba.items()}
    return predict_pulse_from_scores(
        pulse, predicted_per_pulse[0], type_proba_row, known_values[0],
        classes, corpus, mitre, cfg,
    )


def predict_pulses_batch(pulses, model, classes, corpus, mitre, cfg, scrubber=None):
    """Complete MANY pulses efficiently: one classifier call for the whole
    batch instead of one call per pulse (see _score_all for why that matters).
    Output is identical, pulse-for-pulse, to calling predict_pulse in a loop."""
    X, known_values = _build_feature_matrix(pulses, model, scrubber)
    predicted_per_pulse, type_proba = _score_all(model, cfg, X)
    results = []
    for i, pulse in enumerate(pulses):
        type_proba_row = {itype: arr[i] for itype, arr in type_proba.items()}
        results.append(predict_pulse_from_scores(
            pulse, predicted_per_pulse[i], type_proba_row, known_values[i],
            classes, corpus, mitre, cfg,
        ))
    return results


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

    print("Scoring all pulses (batched - this is fast even for large files)...")
    t0 = time.time()
    results = predict_pulses_batch(pulses, model, classes, corpus, mitre, cfg, scrubber)
    print(f"Scored {len(results)} pulse(s) in {time.time() - t0:.1f}s")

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
